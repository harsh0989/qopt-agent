"""The part that makes the agent safe to listen to. Every proposal is applied to the shadow
database, measured against the original query, and only accepted if it passes every gate:
results identical, new indexes actually used, real speedup, no extra work, index not huge.
Indexes are always dropped afterwards, so each proposal is judged against the same baseline."""
from __future__ import annotations

import time
from dataclasses import dataclass
from statistics import median

from pymongo.database import Database
from pymongo.errors import PyMongoError

from .analyzer import summarize
from .fingerprint import Fingerprint, FingerprintBuilder, ResultTooLarge, describe_diff
from .guard import guard_proposal
from .models import IndexSpec, PlanSummary, Proposal, QuerySpec, Verdict
from .queries import explain_query, run_query


@dataclass
class ValidatorConfig:
    runs: int = 5                      # timed runs per variant, after one fingerprinting run
    min_speedup: float = 2.0           # median(baseline) / median(candidate)
    min_saving_ms: float = 20.0        # ignore "2x faster" on queries that were already ~instant
    max_index_to_data_ratio: float = 0.5
    max_result_docs: int = 200_000


@dataclass
class Measurement:
    fingerprint: Fingerprint
    times_ms: list[float]
    plan: PlanSummary

    @property
    def median_ms(self) -> float:
        return median(self.times_ms)


class Validator:
    def __init__(self, shadow: Database, cfg: ValidatorConfig | None = None):
        self.db = shadow
        self.cfg = cfg or ValidatorConfig()

    # ------------------------------------------------------------------ measurement
    @staticmethod
    def fp_mode(spec: QuerySpec) -> str:
        return "sortkeys" if spec.kind == "find" and spec.sort and spec.limit else "multiset"

    def measure(self, spec: QuerySpec, mode: str, sort: list[tuple[str, int]]) -> Measurement:
        fb = FingerprintBuilder(mode, sort, self.cfg.max_result_docs)
        for doc in run_query(self.db, spec):  # also serves as the warm-up run
            fb.add(doc)
        times: list[float] = []
        for _ in range(self.cfg.runs):
            t0 = time.perf_counter()
            for _doc in run_query(self.db, spec):
                pass
            times.append((time.perf_counter() - t0) * 1000)
        return Measurement(fb.build(), times, summarize(explain_query(self.db, spec)))

    def baseline(self, spec: QuerySpec) -> Measurement:
        """Raises ResultTooLarge or PyMongoError if the original cannot be measured on the shadow."""
        return self.measure(spec, self.fp_mode(spec), spec.sort)

    # ------------------------------------------------------------------ index bookkeeping
    def _existing(self) -> dict[str, list[tuple[str, list[tuple[str, int]]]]]:
        out: dict[str, list] = {}
        for c in self.db.list_collection_names():
            if c.startswith("system."):
                continue
            out[c] = [(n, [(k, v) for k, v in info["key"]]) for n, info in self.db[c].index_information().items()]
        return out

    @staticmethod
    def _covered_by(ix: IndexSpec, existing: list[tuple[str, list]]) -> str | None:
        want = [(f, int(d)) for f, d in ix.keys]
        for name, keys in existing:
            have = [(f, int(d) if isinstance(d, (int, float)) else d) for f, d in keys]
            if have[: len(want)] == want:
                return name
        return None

    def _sizes(self, ixs: list[IndexSpec]) -> tuple[int, int]:
        """(total bytes of the new indexes, total data bytes of the collections they live on)"""
        idx_bytes = data_bytes = 0
        for coll in {ix.collection for ix in ixs}:
            stats = next(iter(self.db[coll].aggregate([{"$collStats": {"storageStats": {}}}])))["storageStats"]
            data_bytes += int(stats.get("size", 0))
            for ix in (i for i in ixs if i.collection == coll):
                idx_bytes += int(stats.get("indexSizes", {}).get(ix.name(), 0))
        return idx_bytes, data_bytes

    # ------------------------------------------------------------------ the gates
    def validate(self, orig: QuerySpec, base: Measurement, p: Proposal) -> Verdict:
        v = Verdict()
        problem = guard_proposal(p)
        if problem:
            v.reasons.append(f"blocked before execution: {problem}")
            return v

        existing = self._existing()
        for ix in p.indexes:
            if ix.collection not in existing:
                v.reasons.append(f"unknown collection {ix.collection!r}")
                continue
            covered = self._covered_by(ix, existing[ix.collection])
            if covered:
                v.reasons.append(f"redundant: {ix.label()} is already covered by index '{covered}'")
        if v.reasons:
            return v

        cand_spec = p.rewrite or orig
        created: list[IndexSpec] = []
        cand: Measurement | None = None
        idx_bytes = data_bytes = 0
        cleanup_errors: list[str] = []
        try:
            t0 = time.perf_counter()
            for ix in p.indexes:
                self.db[ix.collection].create_index(ix.keys, name=ix.name())
                created.append(ix)
            v.build_seconds = round(time.perf_counter() - t0, 3)
            if created:
                idx_bytes, data_bytes = self._sizes(created)
            cand = self.measure(cand_spec, base.fingerprint.mode, orig.sort)
        except ResultTooLarge as e:
            v.results_equal = False
            v.reasons.append(f"candidate result is too large to verify: {e}")
        except PyMongoError as e:
            v.reasons.append(f"candidate failed to run on the shadow: {type(e).__name__}: {e}")
        finally:
            for ix in created:
                try:
                    self.db[ix.collection].drop_index(ix.name())
                except PyMongoError as e:
                    cleanup_errors.append(f"{ix.label()}: {e}")
        if cleanup_errors:  # a polluted shadow would invalidate every later measurement
            raise RuntimeError("could not drop experimental indexes: " + "; ".join(cleanup_errors))
        if cand is None:
            return v

        v.baseline_ms = round(base.median_ms, 2)
        v.candidate_ms = round(cand.median_ms, 2)
        v.speedup = round(base.median_ms / max(cand.median_ms, 0.01), 2)
        v.docs_before, v.docs_after = base.plan.docs_examined, cand.plan.docs_examined
        v.index_bytes = idx_bytes or None

        v.results_equal = cand.fingerprint == base.fingerprint
        if not v.results_equal:
            v.reasons.append(f"results differ from the original: {describe_diff(base.fingerprint, cand.fingerprint)}")
        unused = [ix.label() for ix in created if ix.name() not in cand.plan.index_names]
        if unused:
            v.reasons.append(f"index not used by the candidate plan: {', '.join(unused)}")
        saving = base.median_ms - cand.median_ms
        if v.speedup < self.cfg.min_speedup or saving < self.cfg.min_saving_ms:
            v.reasons.append(
                f"not enough improvement: {v.baseline_ms}ms -> {v.candidate_ms}ms "
                f"(need >= {self.cfg.min_speedup}x and >= {self.cfg.min_saving_ms}ms saved)"
            )
        if v.docs_before is not None and v.docs_after is not None and v.docs_after > v.docs_before:
            v.reasons.append(f"examines more documents than the original ({v.docs_before} -> {v.docs_after})")
        if data_bytes and idx_bytes > self.cfg.max_index_to_data_ratio * data_bytes:
            v.reasons.append(f"new index is {idx_bytes / data_bytes:.0%} of the collection's data size")
        v.accepted = not v.reasons
        return v
