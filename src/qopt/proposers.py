"""Proposers turn (query, plan, schema context) into candidate fixes. None of them is trusted:
every proposal goes through guard.py and validator.py before it is reported."""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from bson import json_util
from bson.regex import Regex

from .models import IndexSpec, PlanSummary, Proposal, QuerySpec


@dataclass
class ProposalContext:
    spec: QuerySpec
    plan: PlanSummary
    indexes: dict[str, list[dict]] = field(default_factory=dict)  # collection -> [{"name":..,"keys":[[f,d],..]}]
    sample_docs: dict[str, dict] = field(default_factory=dict)
    doc_counts: dict[str, int] = field(default_factory=dict)


class Proposer(Protocol):
    name: str

    def propose(self, ctx: ProposalContext) -> list[Proposal]: ...


# --------------------------------------------------------------------------- heuristic (ESR)

_RANGE_OPS = {"$gt", "$gte", "$lt", "$lte"}
_RANGE_COMPAT = _RANGE_OPS | {"$ne", "$nin", "$exists"}


def _regex_kind(pattern: str, flags_or_opts: Any) -> str | None:
    case_insensitive = ("i" in flags_or_opts) if isinstance(flags_or_opts, str) else bool(
        isinstance(flags_or_opts, int) and flags_or_opts & re.IGNORECASE
    )
    return "range" if pattern.startswith("^") and not case_insensitive else None


def _classify(cond: Any) -> str | None:
    if isinstance(cond, re.Pattern):
        return _regex_kind(cond.pattern, cond.flags)
    if isinstance(cond, Regex):
        return _regex_kind(cond.pattern, cond.flags)
    if not isinstance(cond, dict) or not any(k.startswith("$") for k in cond):
        return "eq"
    ops = set(cond)
    if ops <= {"$eq", "$in"}:
        return "eq"
    if "$regex" in ops and isinstance(cond["$regex"], str):
        return _regex_kind(cond["$regex"], cond.get("$options", ""))
    if ops & _RANGE_OPS and ops <= _RANGE_COMPAT:
        return "range"
    return None


def _flatten(filt: dict) -> dict | None:
    out: dict = {}
    for k, v in filt.items():
        if k == "$and" and isinstance(v, list):
            for sub in v:
                flat = _flatten(sub) if isinstance(sub, dict) else None
                if flat is None:
                    return None
                for f, c in flat.items():
                    if f in out:
                        return None
                    out[f] = c
        elif k.startswith("$"):
            return None  # $or, $nor, $expr, $text ... not handled by the rule-based advisor
        else:
            out[k] = v
    return out


def esr_keys(filt: dict, sort: list[tuple[str, int]]) -> list[tuple[str, int]] | None:
    """Equality, then Sort, then Range. Returns None when the filter is outside what the rules handle."""
    conds = _flatten(filt)
    if conds is None:
        return None
    eq = [f for f, c in conds.items() if _classify(c) == "eq"]
    rng = [f for f, c in conds.items() if _classify(c) == "range"]
    keys: list[tuple[str, int]] = [(f, 1) for f in eq]
    seen = set(eq)
    for f, d in sort:
        if f not in seen:
            keys.append((f, d))
            seen.add(f)
    for f in rng:
        if f not in seen:
            keys.append((f, 1))
            seen.add(f)
    return keys[:4] or None


def _leading_match_and_sort(spec: QuerySpec) -> tuple[dict, list[tuple[str, int]]] | None:
    if spec.kind == "find":
        return spec.filter, spec.sort
    if spec.pipeline and set(spec.pipeline[0]) == {"$match"}:
        sort: list[tuple[str, int]] = []
        if len(spec.pipeline) > 1 and set(spec.pipeline[1]) == {"$sort"}:
            sort = [(k, int(v)) for k, v in spec.pipeline[1]["$sort"].items()]
        return spec.pipeline[0]["$match"], sort
    return None


class HeuristicProposer:
    """Rule-based baseline: ESR index for the leading filter/sort, plus an index on the foreign
    field of any $lookup the planner is running as a nested-loop join. This is what the LLM has to beat."""

    name = "heuristic"

    def propose(self, ctx: ProposalContext) -> list[Proposal]:
        out: list[Proposal] = []
        esr: IndexSpec | None = None
        parts = _leading_match_and_sort(ctx.spec)
        if parts:
            keys = esr_keys(*parts)
            if keys:
                esr = IndexSpec(collection=ctx.spec.collection, keys=keys)
                out.append(
                    Proposal(kind="index", indexes=[esr], source=self.name,
                             rationale="ESR ordering: equality fields, then sort fields, then range fields")
                )
        lookup_ix: list[IndexSpec] = []
        for lk in ctx.plan.lookups:
            if lk.strategy == "NestedLoopJoin" and lk.foreign and lk.field:
                lookup_ix.append(IndexSpec(collection=lk.foreign, keys=[(lk.field, 1)]))
        for ix in lookup_ix:
            out.append(Proposal(kind="index", indexes=[ix], source=self.name,
                                rationale="$lookup runs as a nested-loop join over an unindexed foreign field"))
        if esr and lookup_ix:
            out.append(Proposal(kind="index", indexes=[esr, *lookup_ix], source=self.name,
                                rationale="ESR index plus lookup index together"))
        return out


# --------------------------------------------------------------------------- LLM

SYSTEM_PROMPT = """You are a MongoDB performance engineer. You are given one slow query, a summary of its \
execution plan, the existing indexes and a sample document for each collection involved. Propose up to 3 \
fixes, best first, by calling submit_proposals.

Rules:
- Prefer adding an index when that solves it. Order compound index fields Equality, then Sort, then Range. \
Consider indexing the foreignField of a $lookup on the foreign collection.
- Never propose an index that already exists or is a prefix of an existing one.
- A rewrite must return exactly the same documents with the same fields; it will be checked by comparing \
results on real data. Never use $out, $merge, $function, $accumulator or $where.
- Write dates as extended JSON, for example {"$date": "2025-01-01T00:00:00Z"}.
- Only propose changes you expect to help. An empty list is a valid answer.
Every proposal is executed on a shadow copy of the database and rejected if it does not help or changes results."""

_KEYS_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"field": {"type": "string"}, "direction": {"enum": [1, -1]}},
        "required": ["field", "direction"],
    },
}

TOOL = {
    "name": "submit_proposals",
    "description": "Submit candidate index and rewrite proposals for the slow query.",
    "input_schema": {
        "type": "object",
        "properties": {
            "proposals": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"enum": ["index", "rewrite"]},
                        "rationale": {"type": "string"},
                        "indexes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"collection": {"type": "string"}, "keys": _KEYS_SCHEMA},
                                "required": ["collection", "keys"],
                            },
                        },
                        "rewrite": {
                            "type": "object",
                            "properties": {
                                "kind": {"enum": ["find", "aggregate"]},
                                "collection": {"type": "string"},
                                "filter": {"type": "object"},
                                "sort": _KEYS_SCHEMA,
                                "projection": {"type": "object"},
                                "limit": {"type": "integer"},
                                "skip": {"type": "integer"},
                                "pipeline": {"type": "array", "items": {"type": "object"}},
                            },
                            "required": ["kind", "collection"],
                        },
                    },
                    "required": ["kind", "rationale"],
                },
            }
        },
        "required": ["proposals"],
    },
}


def _shrink(v: Any, depth: int = 0) -> Any:
    if isinstance(v, str):
        return v[:60]
    if isinstance(v, dict):
        return {k: _shrink(x, depth + 1) for k, x in list(v.items())[:25]}
    if isinstance(v, list):
        return [_shrink(x, depth + 1) for x in v[:2]]
    return v


def render_context(ctx: ProposalContext) -> str:
    body = {
        "query": ctx.spec.model_dump(exclude_defaults=True),
        "plan": ctx.plan.model_dump(exclude_defaults=True),
        "collections": {
            c: {
                "doc_count": ctx.doc_counts.get(c),
                "indexes": ctx.indexes.get(c, []),
                "sample_document": _shrink(ctx.sample_docs.get(c)),
            }
            for c in ctx.indexes
        },
    }
    return json_util.dumps(body, indent=1)


def _pairs(raw: Any) -> list[tuple[str, int]]:
    return [(str(k["field"]), int(k["direction"])) for k in raw]


_DIRECTIONS = {"1": 1, "asc": 1, "ascending": 1, "-1": -1, "desc": -1, "descending": -1}


def _repair_keys(raw: Any, notes: list[str]) -> Any:
    """Bring near-miss key formats to [{"field": f, "direction": d}]. Only unambiguous slips are
    repaired; anything else is returned unchanged so the strict parse still rejects it."""
    if isinstance(raw, dict) and "field" not in raw:
        notes.append("keys sent as a {field: direction} object")
        raw = [{"field": k, "direction": v} for k, v in raw.items()]
    if not isinstance(raw, list):
        return raw
    while len(raw) == 1 and isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], list):
        notes.append("keys nested one level too deep")
        raw = raw[0]
    out = []
    for k in raw:
        if isinstance(k, list) and len(k) == 2 and isinstance(k[0], str):
            notes.append("keys sent as [field, direction] pairs")
            k = {"field": k[0], "direction": k[1]}
        if isinstance(k, dict) and isinstance(k.get("direction"), str):
            d = _DIRECTIONS.get(k["direction"].strip().lower())
            if d is not None:
                notes.append("direction sent as a string")
                k = {**k, "direction": d}
        out.append(k)
    return out


def _repair_item(item: Any, notes: list[str]) -> Any:
    if not isinstance(item, dict):
        return item
    item = dict(item)
    if isinstance(item.get("indexes"), dict):
        notes.append("indexes sent as one object, not a list")
        item["indexes"] = [item["indexes"]]
    if isinstance(item.get("indexes"), list):
        item["indexes"] = [
            {**ix, "keys": _repair_keys(ix.get("keys"), notes)} if isinstance(ix, dict) else ix
            for ix in item["indexes"]
        ]
    if isinstance(item.get("rewrite"), dict) and "sort" in item["rewrite"]:
        item["rewrite"] = {**item["rewrite"], "sort": _repair_keys(item["rewrite"]["sort"], notes)}
    if item.get("kind") is None and (item.get("indexes") or item.get("rewrite")):
        notes.append("kind missing, inferred from the content")
        item["kind"] = "rewrite" if item.get("rewrite") else "index"
    return item


def parse_tool_input(data: dict, default_collection: str) -> tuple[list[Proposal], list[str]]:
    """Validate the model's tool call. Unambiguous format slips (see _repair_keys and _repair_item)
    are repaired and recorded on the proposal's `repairs`, so clean and repaired output can be
    reported separately. Anything still malformed is dropped but counted, because a model that
    often returns malformed output is itself a result worth reporting."""
    data = json_util.loads(json.dumps(data))  # rehydrate {"$date": ...} into datetimes
    proposals: list[Proposal] = []
    errors: list[str] = []
    items = data.get("proposals", [])
    shared_notes: list[str] = []
    if isinstance(items, dict):
        shared_notes.append("proposals sent as one object, not a list")
        items = [items]
    for i, item in enumerate(items):
        notes = list(shared_notes)
        try:
            item = _repair_item(item, notes)
            rewrite = None
            if item.get("rewrite"):
                r = copy.deepcopy(item["rewrite"])
                r["sort"] = _pairs(r.get("sort", []))
                r.setdefault("collection", default_collection)
                rewrite = QuerySpec(**r)
            idx = [IndexSpec(collection=ix["collection"], keys=_pairs(ix["keys"])) for ix in item.get("indexes", [])]
            proposals.append(
                Proposal(kind=item["kind"], indexes=idx, rewrite=rewrite,
                         rationale=str(item.get("rationale", ""))[:500], source="llm",
                         repairs=list(dict.fromkeys(notes)))
            )
        except Exception as e:  # noqa: BLE001 - any malformed item is dropped and recorded
            errors.append(f"proposal {i}: {type(e).__name__}: {e}")
    return proposals, errors


class LLMProposer:
    name = "llm"

    def __init__(self, client: Any = None, model: str | None = None):
        if client is None:
            import anthropic  # imported lazily so the rest of the package works without it

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("QOPT_MODEL", "claude-sonnet-5-5")
        self.name = f"llm:{self.model}"
        self.last_errors: list[str] = []  # from the most recent call only
        self.errors: list[str] = []       # every call so far; what the eval counts

    def propose(self, ctx: ProposalContext) -> list[Proposal]:
        proposals = self._propose(ctx)
        self.errors.extend(self.last_errors)
        return proposals

    def _propose(self, ctx: ProposalContext) -> list[Proposal]:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            tools=[TOOL],
            tool_choice={"type": "tool", "name": "submit_proposals"},
            messages=[{"role": "user", "content": render_context(ctx)}],
        )
        block = next((b for b in resp.content if getattr(b, "type", None) == "tool_use"), None)
        if block is None:
            self.last_errors = ["model returned no tool call"]
            return []
        proposals, self.last_errors = parse_tool_input(dict(block.input), ctx.spec.collection)
        return proposals


# --------------------------------------------------------------------------- adversarial

class AdversarialProposer:
    """Test harness, not a real proposer. Emits proposals that are known to be wrong so the
    validator's catch rate can be measured: an index on a field the query never touches, and a
    rewrite that silently drops part of the query."""

    name = "adversarial"

    def propose(self, ctx: ProposalContext) -> list[Proposal]:
        spec = ctx.spec
        out = [
            Proposal(kind="index", source=self.name, rationale="index on an unrelated field",
                     indexes=[IndexSpec(collection=spec.collection, keys=[("qopt_unrelated_field", 1)])])
        ]
        wrong = spec.model_copy(deep=True)
        if spec.kind == "find" and len(spec.filter) > 1:
            wrong.filter.pop(next(reversed(wrong.filter)))
        elif spec.kind == "find":
            wrong.limit = 1
        elif spec.pipeline and set(spec.pipeline[0]) == {"$match"} and len(spec.pipeline[0]["$match"]) > 1:
            m = wrong.pipeline[0]["$match"]
            m.pop(next(reversed(m)))
        else:
            wrong.pipeline = [*wrong.pipeline, {"$limit": 1}]
        out.append(Proposal(kind="rewrite", rewrite=wrong, source=self.name,
                            rationale="rewrite that drops a condition (changes results)"))
        return out
