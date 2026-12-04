"""Orchestration: primary profiler -> slow shapes -> baseline on shadow -> propose -> validate."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from pymongo.database import Database
from pymongo.errors import PyMongoError

from .collector import collect_slow_shapes
from .fingerprint import ResultTooLarge
from .models import PlanSummary, Proposal, SlowShape, Verdict
from .proposers import ProposalContext, Proposer
from .queries import collections_in_play
from .validator import Validator


@dataclass
class CaseReport:
    shape: SlowShape
    plan: PlanSummary | None = None
    results: list[tuple[Proposal, Verdict]] = field(default_factory=list)
    skipped: str | None = None

    @property
    def best(self) -> tuple[Proposal, Verdict] | None:
        ok = [r for r in self.results if r[1].accepted]
        return max(ok, key=lambda r: r[1].speedup or 0) if ok else None


def build_context(shadow: Database, shape: SlowShape, plan: PlanSummary) -> ProposalContext:
    ctx = ProposalContext(spec=shape.spec, plan=plan)
    for c in collections_in_play(shape.spec):
        if c not in shadow.list_collection_names():
            continue
        ctx.indexes[c] = [
            {"name": n, "keys": [[k, v] for k, v in info["key"]]}
            for n, info in shadow[c].index_information().items()
        ]
        ctx.sample_docs[c] = shadow[c].find_one() or {}
        ctx.doc_counts[c] = shadow[c].estimated_document_count()
    return ctx


def _dedupe(proposals: list[Proposal]) -> list[Proposal]:
    seen, out = set(), []
    for p in proposals:
        key = (tuple(sorted(ix.name() for ix in p.indexes)), repr(p.rewrite.model_dump()) if p.rewrite else "")
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def run_analysis(
    primary: Database,
    shadow: Database,
    proposer: Proposer,
    validator: Validator,
    min_ms: float,
    top_n: int = 10,
    since: datetime | None = None,
) -> list[CaseReport]:
    shapes = collect_slow_shapes(primary, min_ms, since)[:top_n]
    reports: list[CaseReport] = []
    for shape in shapes:
        rep = CaseReport(shape=shape)
        reports.append(rep)
        try:
            base = validator.baseline(shape.spec)
        except ResultTooLarge as e:
            rep.skipped = f"cannot verify results: {e}"
            continue
        except PyMongoError as e:
            rep.skipped = f"original query does not run on the shadow: {e}"
            continue
        rep.plan = base.plan
        for prop in _dedupe(proposer.propose(build_context(shadow, shape, base.plan))):
            rep.results.append((prop, validator.validate(shape.spec, base, prop)))
    return reports
