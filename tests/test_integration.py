"""Run against a real mongod (QOPT_TEST_URI, default localhost:27017). Skipped if none is reachable.
Logic tests use relaxed performance thresholds so they test correctness, not the machine's speed."""
from datetime import timedelta

import pytest

from qopt.collector import collect_slow_shapes, reset_profile
from qopt.models import IndexSpec, Proposal, QuerySpec
from qopt.pipeline import run_analysis
from qopt.proposers import HeuristicProposer
from qopt.seed import END, planted_cases, run_workload
from qopt.validator import Validator, ValidatorConfig

RELAXED = ValidatorConfig(runs=2, min_speedup=0.0, min_saving_ms=-1e9)
STRICT = ValidatorConfig(runs=3, min_speedup=2.0, min_saving_ms=5.0)


def index_names(db):
    return {c: sorted(db[c].index_information()) for c in ("orders", "customers")}


def by_customer():
    return QuerySpec(kind="find", collection="orders", filter={"customer_id": 4242})


def idx(coll, *keys):
    return IndexSpec(collection=coll, keys=list(keys))


def test_good_index_accepted_and_shadow_restored(dbs):
    _, shadow = dbs
    before = index_names(shadow)
    v = Validator(shadow, STRICT)
    spec = by_customer()
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="index", indexes=[idx("orders", ("customer_id", 1))]))
    assert verdict.accepted, verdict.reasons
    assert verdict.speedup > 2 and verdict.results_equal and verdict.index_bytes
    assert index_names(shadow) == before


def test_unrelated_index_rejected_as_unused(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = by_customer()
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="index", indexes=[idx("orders", ("note", 1))]))
    assert not verdict.accepted and any("not used" in r for r in verdict.reasons)


def test_rewrite_that_changes_results_is_rejected(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = QuerySpec(kind="find", collection="orders", filter={"status": "refunded", "country": "DE"})
    wrong = spec.model_copy(update={"filter": {"status": "refunded"}})
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="rewrite", rewrite=wrong))
    assert verdict.results_equal is False and not verdict.accepted
    assert any("results differ" in r for r in verdict.reasons)


def test_equivalent_rewrite_find_to_aggregate_passes_equality(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = by_customer()
    same = QuerySpec(kind="aggregate", collection="orders", pipeline=[{"$match": {"customer_id": 4242}}])
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="rewrite", rewrite=same))
    assert verdict.results_equal is True and verdict.accepted, verdict.reasons


def test_sort_limit_query_equivalence_uses_sort_keys(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = QuerySpec(kind="find", collection="orders", filter={"country": "DE"}, sort=[("total", -1)], limit=20)
    assert v.baseline(spec).fingerprint.mode == "sortkeys"
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="index", indexes=[idx("orders", ("country", 1), ("total", -1))]))
    assert verdict.accepted, verdict.reasons


def test_redundant_index_rejected(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = by_customer()
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="index", indexes=[idx("orders", ("created_at", 1))]))
    assert not verdict.accepted and any("redundant" in r for r in verdict.reasons)


def test_unsafe_rewrite_blocked_and_nothing_written(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = by_customer()
    evil = QuerySpec(kind="aggregate", collection="orders", pipeline=[{"$match": {"customer_id": 4242}}, {"$out": "evil"}])
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="rewrite", rewrite=evil))
    assert not verdict.accepted and "blocked before execution" in verdict.reasons[0]
    assert "evil" not in shadow.list_collection_names()


def test_failed_candidate_is_reported_not_raised(dbs):
    _, shadow = dbs
    v = Validator(shadow, RELAXED)
    spec = by_customer()
    broken = QuerySpec(kind="aggregate", collection="orders", pipeline=[{"$nonsense": {}}])
    verdict = v.validate(spec, v.baseline(spec), Proposal(kind="rewrite", rewrite=broken))
    assert not verdict.accepted and any("failed to run" in r for r in verdict.reasons)


def test_unindexed_lookup_fixed_on_the_other_collection(dbs):
    primary, shadow = dbs
    d = END - timedelta(days=100)
    spec = QuerySpec(kind="aggregate", collection="orders", pipeline=[
        {"$match": {"created_at": {"$gte": d, "$lt": d + timedelta(days=1)}}},
        {"$lookup": {"from": "customers", "localField": "customer_id", "foreignField": "customer_id", "as": "c"}}])
    v = Validator(shadow, STRICT)
    base = v.baseline(spec)
    assert base.plan.lookups and base.plan.lookups[0].strategy == "NestedLoopJoin"
    verdict = v.validate(spec, base, Proposal(kind="index", indexes=[idx("customers", ("customer_id", 1))]))
    assert verdict.accepted, verdict.reasons
    assert verdict.speedup > 10


def test_collector_adds_getmore_time_to_the_originating_query(dbs):
    primary, _ = dbs
    reset_profile(primary, 0)  # log everything
    list(primary.orders.find({"status": "refunded"}))  # >101 docs, so it needs getMore batches
    entries = list(primary["system.profile"].find({"op": {"$in": ["query", "getmore"]}, "ns": primary.name + ".orders"}))
    assert any(e["op"] == "getmore" for e in entries)
    shapes = collect_slow_shapes(primary, 0)
    shape = next(s for s in shapes if s.spec.filter.get("status") == "refunded")
    assert shape.total_ms == pytest.approx(sum(e["millis"] for e in entries))
    primary.command("profile", 0)


def test_heuristic_end_to_end_on_planted_workload(dbs):
    primary, shadow = dbs
    reset_profile(primary, 0)
    cases = [c for c in planted_cases(60000) if c.name in ("by_customer", "country_top_total", "lookup_unindexed", "fast_by_id")]
    run_workload(primary, cases, reps=1)
    cfg = ValidatorConfig(runs=3, min_speedup=2.0, min_saving_ms=3.0)
    before = index_names(shadow)
    reports = run_analysis(primary, shadow, HeuristicProposer(), Validator(shadow, cfg), min_ms=8, top_n=20)
    primary.command("profile", 0)
    fixed = {c.name for r in reports if r.best for c in cases if r.shape.shape_id in c.shape_ids}
    assert {"by_customer", "country_top_total", "lookup_unindexed"} <= fixed
    assert index_names(shadow) == before
