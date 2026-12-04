from __future__ import annotations

from .pipeline import CaseReport


def render(reports: list[CaseReport]) -> str:
    lines: list[str] = []
    for i, r in enumerate(reports, 1):
        s = r.shape
        lines.append(
            f"[{i}] {s.spec.collection}.{s.spec.kind}  shape={s.shape_id}  calls={s.count}  "
            f"avg={s.avg_ms:.0f}ms  total={s.total_ms:.0f}ms"
        )
        if r.skipped:
            lines.append(f"    skipped: {r.skipped}")
            continue
        if r.plan:
            p = r.plan
            lines.append(f"    plan: {' > '.join(dict.fromkeys(p.stages)) or '?'}  docs={p.docs_examined}  returned={p.n_returned}")
            for prob in p.problems:
                lines.append(f"    problem: {prob}")
        if not r.results:
            lines.append("    no proposals")
        for prop, v in sorted(r.results, key=lambda x: not x[1].accepted):
            tag = "ACCEPT" if v.accepted else "REJECT"
            perf = f"{v.baseline_ms}ms -> {v.candidate_ms}ms ({v.speedup}x)" if v.candidate_ms is not None else "not measured"
            src = prop.source + (f", repaired: {'; '.join(prop.repairs)}" if prop.repairs else "")
            lines.append(f"    {tag}  {prop.label()}  [{src}]  {perf}")
            for reason in v.reasons:
                lines.append(f"            - {reason}")
        lines.append("")
    return "\n".join(lines)
