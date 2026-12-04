"""Pool several `qopt eval --out` files into one summary per proposer.

usage: python results/metrics/summarize.py results/metrics/eval_*.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from statistics import median


def main(paths: list[str]) -> None:
    runs = [json.load(open(p)) for p in paths]
    by_prop: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        for r in run["results"]:
            by_prop[r["proposer"]].append(r)

    print(f"{len(runs)} runs, orders per run: {sorted({run['orders'] for run in runs})}\n")
    for name, rs in by_prop.items():
        slow = sum(r["slow_shapes"] for r in rs)
        fixed = sum(r["fixed"] for r in rs)
        props = sum(r["proposals"] for r in rs)
        rejected = sum(r["rejected"] for r in rs)
        repaired = sum(r.get("repaired", 0) for r in rs)
        repaired_ok = sum(r.get("repaired_accepted", 0) for r in rs)
        malformed = sum(r.get("malformed_proposals", 0) or 0 for r in rs)
        known = [r["matches_known_fix"] for r in rs if r["matches_known_fix"] != "n/a"]
        known_ok = sum(int(k.split("/")[0]) for k in known)
        known_n = sum(int(k.split("/")[1]) for k in known)
        cases = [c for r in rs for c in r["per_case"].values() if c["fixed"]]
        speedups = [c["speedup"] for c in cases]
        print(f"== {name}")
        print(f"   slow shapes fixed     {fixed}/{slow} ({100 * fixed / slow:.0f}%)")
        if known_n:
            print(f"   fix = known-good fix  {known_ok}/{known_n}")
        if speedups:
            print(f"   speedup               median {median(speedups):.0f}x, range {min(speedups):.1f}x - {max(speedups):.0f}x")
            before = [c["baseline_ms"] for c in cases]
            after = [c["candidate_ms"] for c in cases]
            print(f"   latency before        median {median(before):.0f} ms (range {min(before):.0f} - {max(before):.0f} ms)")
            print(f"   latency after         median {median(after):.1f} ms (range {min(after):.1f} - {max(after):.1f} ms)")
        print(f"   proposals             {props}, rejected by validator {rejected} ({100 * rejected / props:.0f}%)" if props else "   proposals             0")
        if name.startswith("llm"):
            print(f"   format repaired       {repaired}/{props} proposals, {repaired_ok} of them accepted; malformed dropped {malformed}")
        per_case = defaultdict(list)
        for r in rs:
            for case, c in r["per_case"].items():
                per_case[case].append(f"{c['speedup']}x" if c["fixed"] else "-")
        for case, vals in sorted(per_case.items()):
            print(f"      {case:<24}{'  '.join(f'{v:>8}' for v in vals)}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
