from __future__ import annotations

import hashlib
from typing import Any, Literal

from pydantic import BaseModel, Field


class QuerySpec(BaseModel):
    kind: Literal["find", "aggregate"]
    collection: str
    filter: dict[str, Any] = Field(default_factory=dict)
    sort: list[tuple[str, int]] = Field(default_factory=list)
    projection: dict[str, Any] | None = None
    limit: int = 0
    skip: int = 0
    pipeline: list[dict[str, Any]] = Field(default_factory=list)


class IndexSpec(BaseModel):
    collection: str
    keys: list[tuple[str, int]]

    def name(self) -> str:
        raw = self.collection + "|" + ",".join(f"{f}:{int(d)}" for f, d in self.keys)
        return "qopt_" + hashlib.sha1(raw.encode()).hexdigest()[:10]

    def label(self) -> str:
        cols = ", ".join(f"{f}:{d}" for f, d in self.keys)
        return f"{self.collection}({cols})"


class Proposal(BaseModel):
    kind: Literal["index", "rewrite"]
    indexes: list[IndexSpec] = Field(default_factory=list)
    rewrite: QuerySpec | None = None
    rationale: str = ""
    source: str = ""
    # Format slips fixed while parsing LLM output (e.g. keys sent as [field, dir] pairs). Empty when the
    # output matched the tool schema. Kept so the eval can report clean and repaired proposals separately.
    repairs: list[str] = Field(default_factory=list)

    def label(self) -> str:
        parts = [ix.label() for ix in self.indexes]
        if self.rewrite is not None:
            parts.append(f"rewrite->{self.rewrite.kind}")
        return " + ".join(parts) or "(empty)"


class LookupInfo(BaseModel):
    foreign: str | None = None
    field: str | None = None
    strategy: str | None = None
    index: str | None = None


class PlanSummary(BaseModel):
    namespace: str | None = None
    stages: list[str] = Field(default_factory=list)
    index_names: list[str] = Field(default_factory=list)
    lookups: list[LookupInfo] = Field(default_factory=list)
    docs_examined: int | None = None
    keys_examined: int | None = None
    n_returned: int | None = None
    exec_ms: int | None = None
    has_collscan: bool = False
    has_mem_sort: bool = False
    problems: list[str] = Field(default_factory=list)


class Verdict(BaseModel):
    accepted: bool = False
    reasons: list[str] = Field(default_factory=list)
    baseline_ms: float | None = None
    candidate_ms: float | None = None
    speedup: float | None = None
    docs_before: int | None = None
    docs_after: int | None = None
    index_bytes: int | None = None
    build_seconds: float | None = None
    results_equal: bool | None = None


class SlowShape(BaseModel):
    shape_id: str
    spec: QuerySpec
    count: int
    total_ms: float
    max_ms: float

    @property
    def avg_ms(self) -> float:
        return self.total_ms / max(self.count, 1)
