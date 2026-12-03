"""Turn query descriptions into runnable queries, explain commands and stable shape ids."""
from __future__ import annotations

import hashlib
from typing import Any

from bson import json_util
from pymongo.database import Database

from .models import QuerySpec

_SKIP_AGG_STAGES = {"$collStats", "$indexStats", "$planCacheStats", "$currentOp", "$listSessions"}


def _norm_filter(v: Any) -> Any:
    """Replace literal values with placeholders so queries differing only in parameters share a shape.
    Strings starting with '$' are field paths or operators and are kept."""
    if isinstance(v, dict):
        return {k: _norm_filter(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if any(isinstance(x, (dict, list, tuple)) for x in v):
            return [_norm_filter(x) for x in v]
        return "?[]"
    if isinstance(v, str) and v.startswith("$"):
        return v
    return "?"


def shape_id(spec: QuerySpec) -> str:
    # Only $match stages and find filters are value-normalised. Everything else (limit, sort,
    # group keys) is kept verbatim, which errs on the side of splitting shapes, never merging them.
    pipeline = [
        {"$match": _norm_filter(s["$match"])} if set(s) == {"$match"} else s for s in spec.pipeline
    ]
    payload = {
        "k": spec.kind,
        "c": spec.collection,
        "f": _norm_filter(spec.filter),
        "s": spec.sort,
        "p": spec.projection,
        "l": spec.limit,
        "sk": bool(spec.skip),
        "pl": pipeline,
    }
    return hashlib.sha1(json_util.dumps(payload).encode()).hexdigest()[:12]


def run_query(db: Database, spec: QuerySpec):
    coll = db[spec.collection]
    if spec.kind == "find":
        cur = coll.find(spec.filter, spec.projection or None)
        if spec.sort:
            cur = cur.sort(spec.sort)
        if spec.skip:
            cur = cur.skip(spec.skip)
        if spec.limit:
            cur = cur.limit(abs(spec.limit))
        return cur
    return coll.aggregate(spec.pipeline, allowDiskUse=True)


def explain_query(db: Database, spec: QuerySpec) -> dict:
    if spec.kind == "find":
        inner: dict[str, Any] = {"find": spec.collection}
        if spec.filter:
            inner["filter"] = spec.filter
        if spec.sort:
            inner["sort"] = dict(spec.sort)
        if spec.projection:
            inner["projection"] = spec.projection
        if spec.limit:
            inner["limit"] = abs(spec.limit)
        if spec.skip:
            inner["skip"] = spec.skip
    else:
        inner = {"aggregate": spec.collection, "pipeline": spec.pipeline, "cursor": {}}
    return db.command({"explain": inner, "verbosity": "executionStats"})


def spec_from_profile(entry: dict) -> QuerySpec | None:
    """Rebuild a QuerySpec from a system.profile document. Returns None for anything we cannot
    safely replay (truncated commands, system collections, admin-style aggregates, explain, ...)."""
    cmd = entry.get("command") or {}
    if "$truncated" in cmd or str(entry.get("ns", "")).endswith(".system.profile"):
        return None
    try:
        if isinstance(cmd.get("find"), str):
            if cmd["find"].startswith("system."):
                return None
            return QuerySpec(
                kind="find",
                collection=cmd["find"],
                filter=dict(cmd.get("filter") or {}),
                sort=[(k, int(v)) for k, v in (cmd.get("sort") or {}).items()],
                projection=dict(cmd["projection"]) if cmd.get("projection") else None,
                limit=abs(int(cmd.get("limit", 0))),
                skip=int(cmd.get("skip", 0)),
            )
        if isinstance(cmd.get("aggregate"), str):
            pipeline = [dict(s) for s in cmd.get("pipeline", [])]
            if any(set(s) & _SKIP_AGG_STAGES for s in pipeline):
                return None
            return QuerySpec(kind="aggregate", collection=cmd["aggregate"], pipeline=pipeline)
    except (ValueError, TypeError):
        return None
    return None


def collections_in_play(spec: QuerySpec) -> list[str]:
    """The query's own collection plus any collection pulled in by $lookup/$graphLookup/$unionWith."""
    found = [spec.collection]

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for key in ("$lookup", "$graphLookup"):
                if isinstance(x.get(key), dict) and isinstance(x[key].get("from"), str):
                    found.append(x[key]["from"])
            u = x.get("$unionWith")
            if isinstance(u, str):
                found.append(u)
            elif isinstance(u, dict) and isinstance(u.get("coll"), str):
                found.append(u["coll"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(spec.pipeline)
    return list(dict.fromkeys(found))
