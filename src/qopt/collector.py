"""Read slow operations from the primary's profiler and group them into query shapes.
This is the only code that touches the primary, and it only reads system.profile."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from pymongo.database import Database

from .models import SlowShape
from .queries import shape_id, spec_from_profile


def enable_profiler(db: Database, slowms: int) -> None:
    db.command("profile", 1, slowms=slowms)


def reset_profile(db: Database, slowms: int) -> None:
    db.command("profile", 0)
    db["system.profile"].drop()
    enable_profiler(db, slowms)


def collect_slow_shapes(db: Database, min_ms: float, since: datetime | None = None) -> list[SlowShape]:
    """Group slow find/aggregate calls by shape.

    The profiler logs a find with only the time of its first batch; the rest of a large result set is
    logged as separate 'getmore' entries, linked by cursor id. Two cases follow:
      - the find itself was logged: its getmore time is added to it;
      - the find was fast enough to fall below slowms and was never logged, but later batches were:
        the call is rebuilt from the getmore's 'originatingCommand'.
    Without this, queries with big result sets look fast and are never analysed."""
    query: dict = {"op": {"$in": ["query", "command", "getmore"]}}
    if since is not None:
        query["ts"] = {"$gte": since}
    getmores: dict[tuple, dict] = {}
    calls: list[tuple[dict, float]] = []
    for entry in db["system.profile"].find(query):
        if entry["op"] == "getmore":
            g = getmores.setdefault((entry.get("ns"), entry.get("cursorid")), {"ms": 0.0, "entry": entry})
            g["ms"] += float(entry["millis"])
        else:
            calls.append((entry, float(entry["millis"])))

    logged = set()
    merged: list[tuple[dict, float]] = []
    for entry, ms in calls:
        key = (entry.get("ns"), entry.get("cursorid"))
        if entry.get("cursorid") and key in getmores:
            ms += getmores[key]["ms"]
            logged.add(key)
        merged.append((entry, ms))
    for key, g in getmores.items():
        origin = g["entry"].get("originatingCommand")
        if key not in logged and origin:
            merged.append(({"ns": key[0], "command": origin}, g["ms"]))

    groups: dict[str, SlowShape] = {}
    worst: dict[str, float] = {}
    for entry, ms in merged:
        if ms < min_ms:
            continue
        spec = spec_from_profile(entry)
        if spec is None:
            continue
        sid = shape_id(spec)
        g = groups.get(sid)
        if g is None:
            groups[sid] = SlowShape(shape_id=sid, spec=spec, count=1, total_ms=ms, max_ms=ms)
            worst[sid] = ms
        else:
            g.count += 1
            g.total_ms += ms
            g.max_ms = max(g.max_ms, ms)
            if ms > worst[sid]:  # keep the slowest example as the representative
                g.spec, worst[sid] = spec, ms
    # rank by total time consumed, not by worst single call
    return sorted(groups.values(), key=lambda s: s.total_ms, reverse=True)
