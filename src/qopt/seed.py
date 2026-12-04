"""Synthetic dataset and the planted slow workload. The dataset is seeded and deterministic so
results are reproducible; the planted queries have a known-good fix, which gives the eval a ground truth."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from bson import ObjectId
from pymongo.database import Database

from .models import QuerySpec
from .queries import run_query, shape_id

END = datetime(2026, 1, 1)
COUNTRIES = ["US", "DE", "IN", "BR", "FR", "JP", "GB", "CA", "AU", "MX"]
STATUSES = ["pending", "shipped", "delivered", "cancelled", "refunded"]
STATUS_WEIGHTS = [20, 50, 25, 3, 2]
DAYS = 730
MIN_CUSTOMERS = 20_000  # the planner only uses a hash join for $lookup when the foreign side is small (< 10k docs)


def n_customers(n_orders: int) -> int:
    return max(MIN_CUSTOMERS, n_orders // 20)


def seed(db: Database, n_orders: int, rng_seed: int = 7, batch: int = 10_000) -> None:
    rng = random.Random(rng_seed)
    for c in ("orders", "customers"):
        db[c].drop()
    m = n_customers(n_orders)
    for start in range(0, m, batch):
        db.customers.insert_many(
            [
                {
                    "customer_id": i,
                    "email": f"user{i}@example.com",
                    "country": rng.choice(COUNTRIES),
                    "plan": rng.choice(["free", "pro", "team"]),
                }
                for i in range(start, min(start + batch, m))
            ],
            ordered=False,
        )
    for start in range(0, n_orders, batch):
        db.orders.insert_many(
            [
                {
                    "customer_id": rng.randrange(m),
                    "status": rng.choices(STATUSES, STATUS_WEIGHTS)[0],
                    "created_at": END - timedelta(seconds=rng.randrange(DAYS * 86400)),
                    "total": round(rng.uniform(5, 2000), 2),
                    "country": rng.choice(COUNTRIES),
                    "note": "".join(rng.choices("abcdefghij ", k=60)),
                }
                for _ in range(min(batch, n_orders - start))
            ],
            ordered=False,
        )
    # An index that exists but is in the wrong order for the 'rare_status_recent' query. Indexes like this
    # are common in real systems and are what makes naive "just add an index" advice wrong.
    db.orders.create_index([("created_at", 1), ("status", 1)])


@dataclass
class PlantedCase:
    name: str
    specs: list[QuerySpec]
    expected: tuple[str, tuple[str, ...]] | None  # (collection, leading index fields) of a known-good fix
    note: str = ""
    shape_ids: set[str] = field(default_factory=set)


def planted_cases(n_orders: int) -> list[PlantedCase]:
    m = n_customers(n_orders)
    rng = random.Random(11)
    since = END - timedelta(days=300)
    cases = [
        PlantedCase(
            "by_customer",
            [QuerySpec(kind="find", collection="orders", filter={"customer_id": rng.randrange(m)}) for _ in range(4)],
            ("orders", ("customer_id",)),
            "equality filter with no index",
        ),
        PlantedCase(
            "rare_status_recent",
            [QuerySpec(kind="find", collection="orders", filter={"status": "refunded", "created_at": {"$gte": since}})],
            ("orders", ("status", "created_at")),
            "existing index has the fields in the wrong order",
        ),
        PlantedCase(
            "country_top_total",
            [
                QuerySpec(kind="find", collection="orders", filter={"country": c}, sort=[("total", -1)], limit=20)
                for c in ("DE", "JP", "BR")
            ],
            ("orders", ("country", "total")),
            "filter + sort + limit, collection scan and in-memory sort",
        ),
        PlantedCase(
            "agg_revenue_by_status",
            [
                QuerySpec(
                    kind="aggregate",
                    collection="orders",
                    pipeline=[
                        {"$match": {"country": c, "created_at": {"$gte": END - timedelta(days=200), "$lt": END}}},
                        {"$group": {"_id": "$status", "revenue": {"$sum": "$total"}, "n": {"$sum": 1}}},
                        {"$sort": {"revenue": -1}},
                    ],
                )
                for c in ("US", "IN", "FR")
            ],
            ("orders", ("country", "created_at")),
            "aggregation whose leading $match has no matching index",
        ),
        PlantedCase(
            "lookup_unindexed",
            [
                QuerySpec(
                    kind="aggregate",
                    collection="orders",
                    pipeline=[
                        {"$match": {"created_at": {"$gte": d, "$lt": d + timedelta(days=1)}}},
                        {"$lookup": {"from": "customers", "localField": "customer_id",
                                     "foreignField": "customer_id", "as": "customer"}},
                    ],
                )
                for d in (END - timedelta(days=100), END - timedelta(days=300))
            ],
            ("customers", ("customer_id",)),
            "$lookup into a collection with no index on the join field; the fix is on a different collection",
        ),
        PlantedCase(
            "fast_by_id",
            [QuerySpec(kind="find", collection="orders", filter={"_id": ObjectId()})],
            None,
            "control: already fast, must never show up as slow",
        ),
    ]
    for c in cases:
        c.shape_ids = {shape_id(s) for s in c.specs}
    return cases


def run_workload(db: Database, cases: list[PlantedCase], reps: int = 2) -> None:
    """Execute the planted queries against the primary so its profiler records them."""
    for _ in range(reps):
        for c in cases:
            for spec in c.specs:
                for _doc in run_query(db, spec):
                    pass
