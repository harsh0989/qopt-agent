"""Reduce a raw explain('executionStats') document to the handful of signals that matter.
The walker searches for known keys instead of assuming one layout, because find, classic
aggregate ($cursor stage) and slot-based aggregate (nested queryPlan) explains all differ."""
from __future__ import annotations

from collections import deque
from typing import Any, Iterator

from .models import LookupInfo, PlanSummary


def _walk(node: Any) -> Iterator[dict]:
    q = deque([node])
    while q:
        x = q.popleft()
        if isinstance(x, dict):
            yield x
            q.extend(x.values())
        elif isinstance(x, list):
            q.extend(x)


def _first_with(node: Any, key: str) -> dict | None:
    return next((d for d in _walk(node) if key in d), None)


def summarize(explain: dict) -> PlanSummary:
    out = PlanSummary()
    container = _first_with(explain, "queryPlanner")
    if container is None:
        out.problems.append("explain output had no queryPlanner section")
        return out
    qp = container["queryPlanner"]
    out.namespace = qp.get("namespace")
    winning = qp.get("winningPlan", {})
    db_prefix = (out.namespace.split(".", 1)[0] + ".") if out.namespace and "." in out.namespace else ""

    def bare(ns: str | None) -> str | None:
        """explain reports foreign collections as 'db.collection'; indexes need the bare name."""
        return ns[len(db_prefix):] if ns and db_prefix and ns.startswith(db_prefix) else ns

    # stages and index names come from the winning plan only (rejected plans also name indexes)
    names: set[str] = set()
    for d in _walk(winning):
        if isinstance(d.get("stage"), str):
            out.stages.append(d["stage"])
        if isinstance(d.get("indexName"), str):
            names.add(d["indexName"])
        if d.get("stage") == "EQ_LOOKUP":
            out.lookups.append(
                LookupInfo(
                    foreign=bare(d.get("foreignCollection")),
                    field=d.get("foreignField"),
                    strategy=d.get("strategy"),
                    index=d.get("indexName"),
                )
            )
    for d in _walk(explain):
        if isinstance(d.get("indexesUsed"), list):
            names.update(x for x in d["indexesUsed"] if isinstance(x, str))
    out.index_names = sorted(names)

    es = container.get("executionStats") or (_first_with(explain, "executionStats") or {}).get(
        "executionStats", {}
    )
    out.docs_examined = es.get("totalDocsExamined")
    out.keys_examined = es.get("totalKeysExamined")
    out.n_returned = es.get("nReturned")
    out.exec_ms = es.get("executionTimeMillis")

    out.has_collscan = "COLLSCAN" in out.stages
    out.has_mem_sort = "SORT" in out.stages

    if out.has_collscan:
        out.problems.append(f"full collection scan on {out.namespace}")
    if out.has_mem_sort:
        out.problems.append("in-memory sort (no index provides the sort order)")
    if (
        out.docs_examined is not None
        and out.n_returned is not None
        and out.docs_examined >= 1000
        and out.n_returned / max(out.docs_examined, 1) < 0.1
    ):
        out.problems.append(f"examined {out.docs_examined} documents to return {out.n_returned}")
    for lk in out.lookups:
        if lk.strategy == "NestedLoopJoin":
            out.problems.append(
                f"$lookup into {lk.foreign}.{lk.field} has no usable index (NestedLoopJoin)"
            )
    return out
