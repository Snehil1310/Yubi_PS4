from __future__ import annotations

import html
from collections import Counter
from pathlib import Path
from typing import Any

from src.pipeline import PipelineMetrics
from src.store import VerdictStore

ALL_RULES = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")


def render_report_html(
    store: VerdictStore,
    metrics: PipelineMetrics,
    risk_bound_info: dict[str, Any] | None = None,
    max_drilldown: int = 25,
) -> str:
    """Render a minimal static HTML audit report from stored verdicts."""
    verdicts = store.get_all_verdicts()
    total = len(verdicts)
    rule_counts: Counter[str] = Counter()
    drilldown_rows: list[str] = []

    for v in verdicts:
        for viol in v.violations:
            rule_counts[viol.rule_id] += 1
            if len(drilldown_rows) < max_drilldown:
                ev_map = {int(e["seq"]): e for e in store.get_events(v.call_id)}
                snippets = [
                    f"seq={s} ({ev_map[s]['speaker']}): {ev_map[s]['text'] or '[' + str(ev_map[s]['type']) + ']'}"
                    if s in ev_map
                    else f"seq={s}"
                    for s in viol.evidence_seq[:4]
                ]
                drilldown_rows.append(
                    f"<tr><td>{html.escape(v.call_id)}</td>"
                    f"<td>{html.escape(viol.rule_id)}</td>"
                    f"<td>{html.escape(str(viol.evidence_seq))}</td>"
                    f"<td>{html.escape(' | '.join(snippets))}</td></tr>"
                )

    rule_rows = "".join(
        f"<tr><td>{r}</td><td>{rule_counts.get(r, 0)}</td>"
        f"<td>{(rule_counts.get(r, 0) / total * 100.0) if total else 0.0:.2f}%</td></tr>"
        for r in ALL_RULES
    )

    if risk_bound_info is not None:
        ub = float(risk_bound_info.get("upper_bound", risk_bound_info.get("upper_bound_95", 1.0)))
        rb_text = (
            f"{ub:.4%} (n={risk_bound_info['sample_size']}, "
            f"k={risk_bound_info['residual_violations']}, "
            f"method={html.escape(str(risk_bound_info['method']))})"
        )
    else:
        rb_text = "N/A"

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Voice Agent Audit Report</title>"
        "<style>body{font-family:sans-serif;margin:20px;color:#111}table{border-collapse:collapse;width:100%;margin:12px 0}"
        "th,td{border:1px solid #ccc;padding:6px 8px;text-align:left;font-size:13px}th{background:#f2f2f2}</style>"
        "</head><body>"
        "<h1>Voice Agent Audit Report</h1>"
        f"<p>Policy: <code>{html.escape(metrics.policy_version)}</code> | "
        f"Total: {metrics.total_calls} | PASS: {metrics.pass_count} | "
        f"VIOLATION: {metrics.violation_count} | UNVERIFIABLE: {metrics.unverifiable_count} | "
        f"Elapsed: {metrics.elapsed_seconds:.3f}s | "
        f"Hash: <code>{html.escape(metrics.batch_verdict_hash[:16])}</code></p>"
        f"<p><strong>95% Residual Risk Bound:</strong> {rb_text}</p>"
        "<h2>Per-Rule Violation Rate</h2>"
        "<table><thead><tr><th>Rule</th><th>Count</th><th>Rate</th></tr></thead>"
        f"<tbody>{rule_rows}</tbody></table>"
        f"<h2>Evidence Drill-Down (Top {len(drilldown_rows)})</h2>"
        "<table><thead><tr><th>Call ID</th><th>Rule</th><th>Seq</th><th>Evidence</th></tr></thead>"
        f"<tbody>{''.join(drilldown_rows) or '<tr><td colspan=4>None</td></tr>'}</tbody></table>"
        "</body></html>"
    )


def write_report_html(
    out_path: Path | str,
    store: VerdictStore,
    metrics: PipelineMetrics,
    risk_bound_info: dict[str, Any] | None = None,
) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = render_report_html(store=store, metrics=metrics, risk_bound_info=risk_bound_info)
    path.write_text(content, encoding="utf-8")
    return path
