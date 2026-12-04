"""qopt: find slow MongoDB queries, propose fixes, and validate each one on a shadow database."""
from __future__ import annotations

import argparse
import sys

from .collector import reset_profile
from .config import ConfigError, Settings
from .pipeline import run_analysis
from .report import render
from .validator import Validator, ValidatorConfig


def _proposer(name: str, settings: Settings):
    from .proposers import AdversarialProposer, HeuristicProposer, LLMProposer

    if name == "heuristic":
        return HeuristicProposer()
    if name == "adversarial":
        return AdversarialProposer()
    if name == "llm":
        return LLMProposer(model=settings.model)
    if name.startswith("llm:"):  # llm:<model>, so one eval can compare several models
        return LLMProposer(model=name[len("llm:"):])
    raise SystemExit(f"unknown proposer {name!r}")


def _cfg(a: argparse.Namespace) -> ValidatorConfig:
    return ValidatorConfig(runs=a.runs, min_speedup=a.min_speedup, min_saving_ms=a.min_saving_ms)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qopt", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--runs", type=int, default=5, help="timed runs per variant")
        p.add_argument("--min-speedup", type=float, default=2.0)
        p.add_argument("--min-saving-ms", type=float, default=20.0)

    p = sub.add_parser("seed", help="load demo data into the primary")
    p.add_argument("--orders", type=int, default=500_000)

    sub.add_parser("clone", help="copy primary -> shadow")

    p = sub.add_parser("workload", help="enable the profiler on the primary and run the planted slow queries")
    p.add_argument("--slowms", type=int, default=50)
    p.add_argument("--orders", type=int, default=500_000, help="must match the seeded size")
    p.add_argument("--reps", type=int, default=2)

    p = sub.add_parser("analyze", help="read slow queries from the primary, propose and validate fixes on the shadow")
    p.add_argument("--proposer", default="heuristic", choices=["heuristic", "llm", "adversarial"])
    p.add_argument("--min-ms", type=float, default=50)
    p.add_argument("--top", type=int, default=10)
    common(p)

    p = sub.add_parser("eval", help="seed, clone, run workload and score one or more proposers")
    p.add_argument("--orders", type=int, default=200_000)
    p.add_argument("--slowms", type=int, default=20)
    p.add_argument("--proposers", default="heuristic,adversarial")
    p.add_argument("--out", default=None)
    common(p)

    a = ap.parse_args(argv)
    settings = Settings.from_env()
    try:
        primary, shadow = settings.connect()
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if a.cmd == "seed":
        from .seed import seed

        seed(primary, a.orders)
        print(f"seeded {a.orders} orders into {settings.primary_db}")
    elif a.cmd == "clone":
        from .clone import clone_db

        print(clone_db(primary, shadow))
    elif a.cmd == "workload":
        from .seed import planted_cases, run_workload

        reset_profile(primary, a.slowms)
        run_workload(primary, planted_cases(a.orders), a.reps)
        print("workload executed; profiler is on")
    elif a.cmd == "analyze":
        reports = run_analysis(primary, shadow, _proposer(a.proposer, settings), Validator(shadow, _cfg(a)), a.min_ms, a.top)
        print(render(reports))
    elif a.cmd == "eval":
        from .evaluate import dump, format_table, run_eval

        names = [n.strip() for n in a.proposers.split(",") if n.strip()]
        res = run_eval(primary, shadow, [_proposer(n, settings) for n in names], a.orders, a.slowms, _cfg(a))
        print(format_table(res))
        if a.out:
            dump(res, a.out)
            print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
