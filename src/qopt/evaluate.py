"""End-to-end evaluation on the planted workload. Reports three things per proposer:
how many slow query shapes got a validated fix, the median speedup of those fixes, and how many
of the proposals the validator rejected (the 'bad suggestions caught' number)."""
from __future__ import annotations

from statistics import median
from typing import Callable

from bson import json_util
from pymongo.database import Database

from .clone import clone_db
from .collector import reset_profile
from .pipeline import CaseReport, run_analysis
from .proposers import Proposer
from .seed import PlantedCase, planted_cases, run_workload, seed
from .validator import Validator, ValidatorConfig


def score(reports: list[CaseReport], cases: list[PlantedCase], proposer_name: str) -> dict:
    by_shape = {sid: c for c in cases for sid in c.shape_ids}
    planted_seen = {by_shape[r.shape.shape_id].name for r in reports if r.shape.shape_id in by_shape}
    expected = {c.name for c in cases if c.expected}
    fixed, speedups, matches = [], [], []
    total_props = rejected = repaired = repaired_accepted = 0
    per_case = {}
    for r in reports:
        case = by_shape.get(r.shape.shape_id)
        for p, v in r.results:
            total_props += 1
            rejected += 0 if v.accepted else 1
            if p.repairs:
                repaired += 1
                repaired_accepted += 1 if v.accepted else 0
        best = r.best
        if best:
            fixed.append(r)
            speedups.append(best[1].speedup or 0)
            if case and case.expected:
                coll, lead = case.expected
                ok = any(
                    ix.collection == coll and tuple(f for f, _ in ix.keys)[: len(lead)] == lead
                    for ix in best[0].indexes
                )
                matches.append(ok)
        if case:
            per_case[case.name] = {
                "fixed": best is not None,
                "speedup": best[1].speedup if best else None,
                "fix": best[0].label() if best else None,
                "fix_repaired": bool(best and best[0].repairs),
                "baseline_ms": best[1].baseline_ms if best else None,
                "candidate_ms": best[1].candidate_ms if best else None,
                "calls": r.shape.count,
                "proposals": len(r.results),
            }
    n = len(reports)
    return {
        "proposer": proposer_name,
        "slow_shapes": n,
        "planted_found": sorted(planted_seen),
        "planted_missed": sorted(expected - planted_seen),
        "fixed": len(fixed),
        "fixed_pct": round(100 * len(fixed) / n, 1) if n else 0.0,
        "median_speedup": round(median(speedups), 1) if speedups else None,
        "matches_known_fix": f"{sum(matches)}/{len(matches)}" if matches else "n/a",
        "proposals": total_props,
        "rejected": rejected,
        "rejected_pct": round(100 * rejected / total_props, 1) if total_props else None,
        "repaired": repaired,                    # proposals that only parsed after a format repair
        "repaired_accepted": repaired_accepted,  # of those, how many passed every validator gate
        "per_case": per_case,
    }


def run_eval(
    primary: Database,
    shadow: Database,
    proposers: list[Proposer],
    n_orders: int,
    slowms: int,
    cfg: ValidatorConfig,
    reps: int = 2,
    log: Callable[[str], None] = print,
) -> dict:
    log(f"seeding {n_orders} orders on the primary ...")
    seed(primary, n_orders)
    log("cloning to the shadow ...")
    clone_db(primary, shadow)
    reset_profile(primary, slowms)
    cases = planted_cases(n_orders)
    log("running the planted workload on the primary ...")
    run_workload(primary, cases, reps)
    validator = Validator(shadow, cfg)
    out = {"orders": n_orders, "slowms": slowms, "results": []}
    for prop in proposers:
        log(f"analysing with '{prop.name}' ...")
        errors = getattr(prop, "errors", None)  # cumulative over every slow shape the proposer saw
        n_before = len(errors) if errors is not None else 0
        reports = run_analysis(primary, shadow, prop, validator, min_ms=slowms, top_n=20)
        out["results"].append(score(reports, cases, prop.name))
        if errors is not None:
            out["results"][-1]["malformed_proposals"] = len(errors) - n_before
    return out


def format_table(res: dict) -> str:
    w = max([12, *(len(r["proposer"]) + 2 for r in res["results"])])
    head = (f"{'proposer':<{w}}{'slow':>5}{'fixed':>7}{'fixed%':>8}{'median x':>10}{'known fix':>11}{'props':>7}"
            f"{'rejected%':>11}{'repaired':>10}{'malformed':>11}")
    rows = [head, "-" * len(head)]
    for r in res["results"]:
        rows.append(
            f"{r['proposer']:<{w}}{r['slow_shapes']:>5}{r['fixed']:>7}{r['fixed_pct']:>8}"
            f"{str(r['median_speedup']):>10}{r['matches_known_fix']:>11}{r['proposals']:>7}{str(r['rejected_pct']):>11}"
            f"{r['repaired']:>10}{str(r.get('malformed_proposals', '-')):>11}"
        )
    return "\n".join(rows)


def dump(res: dict, path: str) -> None:
    with open(path, "w") as f:
        f.write(json_util.dumps(res, indent=1))
