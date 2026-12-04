from __future__ import annotations

from pymongo import IndexModel
from pymongo.database import Database

_KEPT_OPTIONS = ("unique", "sparse", "partialFilterExpression", "expireAfterSeconds", "collation")


def clone_db(src: Database, dst: Database, batch: int = 5000) -> dict[str, int]:
    """Copy every collection and its indexes. Reads the primary heavily: point src at a secondary
    or at a restored backup for anything real."""
    counts: dict[str, int] = {}
    for name in src.list_collection_names():
        if name.startswith("system."):
            continue
        dst[name].drop()
        buf, n = [], 0
        for doc in src[name].find({}, batch_size=batch):
            buf.append(doc)
            if len(buf) >= batch:
                dst[name].insert_many(buf, ordered=False)
                n += len(buf)
                buf = []
        if buf:
            dst[name].insert_many(buf, ordered=False)
            n += len(buf)
        models = []
        for ix in src[name].list_indexes():
            if ix["name"] == "_id_":
                continue
            opts = {k: ix[k] for k in _KEPT_OPTIONS if k in ix}
            models.append(IndexModel(list(ix["key"].items()), name=ix["name"], **opts))
        if models:
            dst[name].create_indexes(models)
        counts[name] = n
    return counts
