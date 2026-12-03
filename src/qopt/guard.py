"""Static checks on proposals before anything is executed. The proposer is an LLM reading data
that may contain adversarial text, so its output is treated as untrusted."""
from __future__ import annotations

from typing import Any

from .models import Proposal

FORBIDDEN = {"$out", "$merge", "$function", "$accumulator", "$where"}
MAX_INDEX_FIELDS = 4
MAX_INDEXES_PER_PROPOSAL = 3


def _find_forbidden(x: Any) -> str | None:
    if isinstance(x, dict):
        for k, v in x.items():
            if k in FORBIDDEN:
                return k
            hit = _find_forbidden(v)
            if hit:
                return hit
    elif isinstance(x, list):
        for v in x:
            hit = _find_forbidden(v)
            if hit:
                return hit
    return None


def guard_proposal(p: Proposal) -> str | None:
    """Return a rejection reason, or None if the proposal may be executed on the shadow."""
    if not p.indexes and p.rewrite is None:
        return "empty proposal"
    if len(p.indexes) > MAX_INDEXES_PER_PROPOSAL:
        return f"more than {MAX_INDEXES_PER_PROPOSAL} indexes in one proposal"
    for ix in p.indexes:
        if not ix.keys or len(ix.keys) > MAX_INDEX_FIELDS:
            return f"index on {ix.collection} must have 1 to {MAX_INDEX_FIELDS} fields"
        for f, d in ix.keys:
            if d not in (1, -1):
                return f"unsupported index direction {d!r} on {f}"
            if not f or f.startswith("$"):
                return f"invalid index field name {f!r}"
        if [f for f, _ in ix.keys] == ["_id"]:
            return "an index on _id alone already exists"
    if p.rewrite is not None:
        hit = _find_forbidden(p.rewrite.model_dump())
        if hit:
            return f"rewrite uses forbidden operator {hit}"
    return None
