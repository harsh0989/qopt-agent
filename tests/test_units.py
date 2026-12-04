"""Tests that need no database."""
import random
from datetime import datetime
from types import SimpleNamespace

import pytest

from qopt.analyzer import summarize
from qopt.config import ConfigError, Settings
from qopt.fingerprint import FingerprintBuilder
from qopt.guard import guard_proposal
from qopt.models import IndexSpec, PlanSummary, Proposal, QuerySpec
from qopt.proposers import LLMProposer, ProposalContext, esr_keys, parse_tool_input
from qopt.queries import shape_id, spec_from_profile


# ---------------------------------------------------------------- shapes
def f(**kw):
    return QuerySpec(kind="find", collection="orders", **kw)


def test_shape_ignores_literals_but_not_structure():
    assert shape_id(f(filter={"a": 1})) == shape_id(f(filter={"a": 2}))
    assert shape_id(f(filter={"a": {"$in": [1, 2]}})) == shape_id(f(filter={"a": {"$in": [5, 6, 7]}}))
    assert shape_id(f(filter={"a": 1})) != shape_id(f(filter={"b": 1}))
    assert shape_id(f(filter={"a": 1}, sort=[("t", 1)])) != shape_id(f(filter={"a": 1}, sort=[("t", -1)]))


def test_shape_keeps_group_keys_apart():
    mk = lambda key: QuerySpec(kind="aggregate", collection="o", pipeline=[{"$match": {"a": 1}}, {"$group": {"_id": key}}])
    assert shape_id(mk("$status")) != shape_id(mk("$country"))


def test_spec_from_profile():
    ok = spec_from_profile({"ns": "d.orders", "command": {"find": "orders", "filter": {"a": 1}, "sort": {"t": -1}, "limit": 5}})
    assert ok.sort == [("t", -1)] and ok.limit == 5
    assert spec_from_profile({"ns": "d.system.profile", "command": {"find": "system.profile"}}) is None
    assert spec_from_profile({"ns": "d.orders", "command": {"explain": {"find": "orders"}}}) is None
    assert spec_from_profile({"ns": "d.orders", "command": {"find": "orders", "$truncated": "x"}}) is None
    assert spec_from_profile({"ns": "d.orders", "command": {"aggregate": "orders", "pipeline": [{"$collStats": {}}]}}) is None


# ---------------------------------------------------------------- fingerprints
def test_multiset_fingerprint_ignores_order_and_float_noise():
    docs = [{"_id": i, "x": random.random()} for i in range(200)]
    a, b = FingerprintBuilder("multiset", [], 10**6), FingerprintBuilder("multiset", [], 10**6)
    for d in docs:
        a.add(d)
    for d in reversed(docs):
        b.add({**d, "x": d["x"] + 1e-13})  # same value summed in a different order
    assert a.build() == b.build()


def test_multiset_fingerprint_detects_changes():
    a, b = FingerprintBuilder("multiset", [], 10**6), FingerprintBuilder("multiset", [], 10**6)
    for i in range(10):
        a.add({"_id": i})
        b.add({"_id": i if i != 3 else 99})
    assert a.build() != b.build()


def test_sortkeys_mode_compares_sort_values_not_tied_rows():
    sort = [("t", -1)]
    a, b = FingerprintBuilder("sortkeys", sort, 100), FingerprintBuilder("sortkeys", sort, 100)
    a.add({"_id": 1, "t": 5}); a.add({"_id": 2, "t": 5})
    b.add({"_id": 2, "t": 5}); b.add({"_id": 1, "t": 5})  # tie broken differently
    assert a.build() == b.build()
    c = FingerprintBuilder("sortkeys", sort, 100)
    c.add({"_id": 1, "t": 4}); c.add({"_id": 2, "t": 5})
    assert a.build() != c.build()


# ---------------------------------------------------------------- ESR heuristic
def test_esr_orders_equality_sort_range():
    assert esr_keys({"status": "x", "created_at": {"$gte": 1}, "country": "DE"}, [("total", -1)]) == [
        ("status", 1), ("country", 1), ("total", -1), ("created_at", 1)]


def test_esr_edge_cases():
    assert esr_keys({"$or": [{"a": 1}, {"b": 2}]}, []) is None
    assert esr_keys({"a": {"$in": [1, 2]}}, []) == [("a", 1)]
    assert esr_keys({"$and": [{"a": 1}, {"b": {"$gt": 2}}]}, []) == [("a", 1), ("b", 1)]
    assert esr_keys({"a": {"$regex": "^abc"}}, []) == [("a", 1)]
    assert esr_keys({"a": {"$regex": "abc"}}, []) is None  # unanchored regex cannot use index bounds
    assert esr_keys({"a": 1}, [("a", -1)]) == [("a", 1)]   # field already placed as equality
    assert esr_keys({"a": {"$ne": 1}}, []) is None


# ---------------------------------------------------------------- guard
def idx(*pairs, coll="orders"):
    return IndexSpec(collection=coll, keys=list(pairs))


def test_guard():
    assert guard_proposal(Proposal(kind="index", indexes=[idx(("a", 1))])) is None
    assert guard_proposal(Proposal(kind="index")) == "empty proposal"
    assert "1 to 4" in guard_proposal(Proposal(kind="index", indexes=[idx(*[(f"f{i}", 1) for i in range(5)])]))
    assert "direction" in guard_proposal(Proposal(kind="index", indexes=[idx(("a", 2))]))
    assert "_id" in guard_proposal(Proposal(kind="index", indexes=[idx(("_id", 1))]))
    assert "invalid" in guard_proposal(Proposal(kind="index", indexes=[idx(("$x", 1))]))
    bad = QuerySpec(kind="aggregate", collection="orders", pipeline=[{"$match": {}}, {"$out": "evil"}])
    assert "$out" in guard_proposal(Proposal(kind="rewrite", rewrite=bad))
    js = QuerySpec(kind="find", collection="orders", filter={"$where": "sleep(1000)"})
    assert "$where" in guard_proposal(Proposal(kind="rewrite", rewrite=js))


# ---------------------------------------------------------------- analyzer on hand-written explains
def test_summarize_find_collscan_and_sort():
    ex = {"queryPlanner": {"namespace": "d.o", "winningPlan": {"stage": "SORT", "inputStage": {"stage": "COLLSCAN"}},
                           "rejectedPlans": [{"stage": "IXSCAN", "indexName": "rejected_ix"}]},
          "executionStats": {"nReturned": 5, "totalDocsExamined": 20000, "totalKeysExamined": 0, "executionTimeMillis": 40}}
    s = summarize(ex)
    assert s.has_collscan and s.has_mem_sort and s.docs_examined == 20000
    assert "rejected_ix" not in s.index_names
    assert any("examined 20000" in p for p in s.problems)


def test_summarize_sbe_lookup_strips_db_prefix_and_flags_nested_loop():
    ex = {"queryPlanner": {"namespace": "shop.orders", "winningPlan": {"queryPlan": {
        "stage": "EQ_LOOKUP", "foreignCollection": "shop.customers", "foreignField": "cid", "strategy": "NestedLoopJoin",
        "inputStage": {"stage": "IXSCAN", "indexName": "created_1"}}}},
          "executionStats": {"nReturned": 3, "totalDocsExamined": 10, "totalKeysExamined": 10}}
    s = summarize(ex)
    assert s.lookups[0].foreign == "customers" and s.lookups[0].strategy == "NestedLoopJoin"
    assert s.index_names == ["created_1"]
    assert any("NestedLoopJoin" in p for p in s.problems)


def test_summarize_classic_aggregate_cursor_stage():
    ex = {"stages": [{"$cursor": {"queryPlanner": {"namespace": "d.o", "winningPlan": {"stage": "IXSCAN", "indexName": "a_1"}},
                                  "executionStats": {"nReturned": 1, "totalDocsExamined": 1, "totalKeysExamined": 1}}}, {"$group": {}}]}
    s = summarize(ex)
    assert s.index_names == ["a_1"] and s.docs_examined == 1


# ---------------------------------------------------------------- LLM output parsing (no API call)
def test_parse_tool_input_valid_and_malformed():
    data = {"proposals": [
        {"kind": "index", "rationale": "ESR", "indexes": [{"collection": "orders", "keys": [{"field": "a", "direction": 1}]}]},
        {"kind": "rewrite", "rationale": "r", "rewrite": {"kind": "find", "collection": "orders",
         "filter": {"t": {"$gte": {"$date": "2025-01-01T00:00:00Z"}}}, "sort": [{"field": "t", "direction": -1}], "limit": 3}},
        {"kind": "index", "rationale": "broken", "indexes": [{"collection": "orders", "keys": [{"field": "a"}]}]},
    ]}
    props, errors = parse_tool_input(data, "orders")
    assert len(props) == 2 and len(errors) == 1
    assert props[0].indexes[0].keys == [("a", 1)]
    assert isinstance(props[1].rewrite.filter["t"]["$gte"], datetime)  # extended JSON was rehydrated
    assert props[1].rewrite.sort == [("t", -1)]


def test_parse_tool_input_repairs_near_misses_and_records_them():
    # formats seen from qwen2.5:14b and gemma4 through Ollama, which does not enforce the tool schema
    data = {"proposals": [
        {"kind": "index", "rationale": "pairs", "indexes": [{"collection": "orders", "keys": [["country", 1], ["total", -1]]}]},
        {"kind": "index", "rationale": "nested", "indexes": [{"collection": "orders", "keys": [[["customer_id", 1]]]}]},
        {"kind": None, "rationale": "ASC", "indexes": [{"collection": "orders", "keys": [{"field": "a", "direction": "ASC"}]}]},
        {"kind": "index", "rationale": "object", "indexes": {"collection": "orders", "keys": {"b": -1}}},
        {"kind": "index", "rationale": "clean", "indexes": [{"collection": "orders", "keys": [{"field": "c", "direction": 1}]}]},
    ]}
    props, errors = parse_tool_input(data, "orders")
    assert errors == []
    assert [p.indexes[0].keys for p in props] == [
        [("country", 1), ("total", -1)], [("customer_id", 1)], [("a", 1)], [("b", -1)], [("c", 1)]]
    assert props[0].repairs == ["keys sent as [field, direction] pairs"]
    assert "keys nested one level too deep" in props[1].repairs
    assert set(props[2].repairs) == {"direction sent as a string", "kind missing, inferred from the content"}
    assert set(props[3].repairs) == {"indexes sent as one object, not a list", "keys sent as a {field: direction} object"}
    assert props[4].repairs == []  # schema-conformant output is not marked


def test_parse_tool_input_single_object_and_unrepairable():
    props, errors = parse_tool_input({"proposals": {"kind": "index", "rationale": "x",
                                     "indexes": [{"collection": "o", "keys": [{"field": "a", "direction": 1}]}]}}, "o")
    assert len(props) == 1 and props[0].repairs == ["proposals sent as one object, not a list"]
    # ambiguous slips stay malformed: an unknown direction word, a direction that is an object, a bare field name
    for keys in ([{"field": "a", "direction": "up"}], [["a", {"$x": 1}]], ["a"]):
        props, errors = parse_tool_input({"proposals": [{"kind": "index", "rationale": "x",
                                          "indexes": [{"collection": "o", "keys": keys}]}]}, "o")
        assert props == [] and len(errors) == 1, keys


def test_llm_proposer_with_fake_client():
    block = SimpleNamespace(type="tool_use", input={"proposals": [
        {"kind": "index", "rationale": "x", "indexes": [{"collection": "orders", "keys": [{"field": "a", "direction": 1}]}]}]})
    calls = {}

    class FakeMessages:
        def create(self, **kw):
            calls.update(kw)
            return SimpleNamespace(content=[block])

    p = LLMProposer(client=SimpleNamespace(messages=FakeMessages()), model="m")
    ctx = ProposalContext(spec=f(filter={"a": 1}), plan=PlanSummary(), indexes={"orders": []}, sample_docs={"orders": {"a": 1}}, doc_counts={"orders": 5})
    out = p.propose(ctx)
    assert len(out) == 1 and out[0].source == "llm"
    assert calls["tool_choice"] == {"type": "tool", "name": "submit_proposals"}
    assert '"doc_count": 5' in calls["messages"][0]["content"]


def test_llm_proposer_survives_missing_tool_call():
    p = LLMProposer(client=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[]))), model="m")
    assert p.propose(ProposalContext(spec=f(), plan=PlanSummary())) == [] and p.last_errors


def test_llm_proposer_counts_malformed_output_over_every_call():
    # one malformed proposal per call; the eval must see all three, not only the last call's
    bad = SimpleNamespace(type="tool_use", input={"proposals": [
        {"kind": "index", "rationale": "x", "indexes": [{"collection": "orders", "keys": [{"field": "a", "direction": "up"}]}]}]})
    good = SimpleNamespace(type="tool_use", input={"proposals": []})
    replies = iter([bad, bad, bad, good])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: SimpleNamespace(content=[next(replies)])))
    p = LLMProposer(client=client, model="m")
    for _ in range(4):
        p.propose(ProposalContext(spec=f(), plan=PlanSummary()))
    assert p.last_errors == [] and len(p.errors) == 3


# ---------------------------------------------------------------- config
def test_shadow_must_differ_from_primary():
    with pytest.raises(ConfigError):
        Settings(primary_uri="mongodb://h:1", shadow_uri="mongodb://h:1", primary_db="x", shadow_db="x").check()
    Settings(primary_uri="mongodb://h:1", shadow_uri="mongodb://h:1", primary_db="x", shadow_db="y").check()  # allowed (test setups)
    Settings(primary_uri="mongodb://h:1", shadow_uri="mongodb://h:2", primary_db="x", shadow_db="x").check()


# ---------------------------------------------------------------- collector on a fake profile
class _FakeColl:
    def __init__(self, rows):
        self.rows = rows

    def find(self, _query):
        return iter(self.rows)


class _FakeDb:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, _name):
        return _FakeColl(self.rows)


def _find_cmd():
    return {"find": "orders", "filter": {"status": "refunded"}}


def test_collector_getmore_when_find_was_also_logged():
    from qopt.collector import collect_slow_shapes

    rows = [
        {"op": "query", "ns": "d.orders", "millis": 10, "cursorid": 7, "command": _find_cmd()},
        {"op": "getmore", "ns": "d.orders", "millis": 90, "cursorid": 7, "originatingCommand": _find_cmd()},
    ]
    shapes = collect_slow_shapes(_FakeDb(rows), 50)
    assert len(shapes) == 1 and shapes[0].total_ms == 100 and shapes[0].count == 1


def test_collector_rebuilds_call_when_only_getmore_was_logged():
    from qopt.collector import collect_slow_shapes

    # the initial find was below slowms and never logged; only its slow getMore batches were
    rows = [
        {"op": "getmore", "ns": "d.orders", "millis": 60, "cursorid": 9, "originatingCommand": _find_cmd()},
        {"op": "getmore", "ns": "d.orders", "millis": 70, "cursorid": 9, "originatingCommand": _find_cmd()},
    ]
    shapes = collect_slow_shapes(_FakeDb(rows), 50)
    assert len(shapes) == 1 and shapes[0].total_ms == 130 and shapes[0].spec.filter == {"status": "refunded"}


def test_collector_ignores_fast_calls():
    from qopt.collector import collect_slow_shapes

    rows = [{"op": "query", "ns": "d.orders", "millis": 5, "command": _find_cmd()}]
    assert collect_slow_shapes(_FakeDb(rows), 50) == []
