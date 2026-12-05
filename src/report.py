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
    max_drilldown: int = 50,
) -> str:
    """Render a self-contained static HTML audit report from stored verdicts."""
    verdicts = store.get_all_verdicts()
    total = len(verdicts)
    rule_counts: Counter[str] = Counter()
    drilldown_rows: list[str] = []

    for v in verdicts:
        for viol in v.violations:
            rule_counts[viol.rule_id] += 1
            if len(drilldown_rows) < max_drilldown:
                ev_map = {int(e["seq"]): e for e in store.get_events(v.call_id)}
                snippets: list[str] = []
                for seq in viol.evidence_seq[:5]:
                    ev = ev_map.get(seq)
                    if ev is not None:
                        text = str(ev["text"] or f"[{ev['type']}]")
                        snippets.append(f"seq={seq} ({ev['speaker']}): {text}")
                    else:
                        snippets.append(f"seq={seq}")
                drilldown_rows.append(
                    "<tr>"
                    f"<td><code>{html.escape(v.call_id)}</code></td>"
                    f"<td><span class='badge'>{html.escape(viol.rule_id)}</span></td>"
                    f"<td><code>{html.escape(str(viol.evidence_seq))}</code></td>"
                    f"<td>{html.escape(' | '.join(snippets))}</td>"
                    "</tr>"
                )

    rule_rows: list[str] = []
    for rule_id in ALL_RULES:
        cnt = rule_counts.get(rule_id, 0)
        rate = (cnt / total * 100.0) if total > 0 else 0.0
        rule_rows.append(
            "<tr>"
            f"<td><strong>{rule_id}</strong></td>"
            f"<td>{cnt}</td>"
            f"<td>{rate:.2f}%</td>"
            "</tr>"
        )

    if risk_bound_info is not None:
        rb_html = (
            f"{risk_bound_info['upper_bound']:.4%} "
            f"(n={risk_bound_info['sample_size']}, k={risk_bound_info['residual_violations']}, "
            f"method={html.escape(str(risk_bound_info['method']))})"
        )
    else:
        rb_html = "Pending Phase 2 stratified sampler"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Voice Agent Compliance Audit Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .card {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; }}
  .label {{ font-size: 0.8rem; color: #6b7280; text-transform: uppercase; }}
  .value {{ font-size: 1.4rem; font-weight: 700; margin-top: 0.25rem; }}
  .meta {{ font-size: 0.85rem; color: #4b5563; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e5e7eb; margin-bottom: 2rem; }}
  th, td {{ text-align: left; padding: 0.65rem 0.75rem; border-bottom: 1px solid #e5e7eb; font-size: 0.9rem; vertical-align: top; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 0.15rem 0.45rem; border-radius: 4px; background: #fee2e2; color: #991b1b; font-weight: 600; font-size: 0.8rem; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.82rem; }}
</style>
</head>
<body>
  <h1>Voice Agent Compliance Audit Report</h1>
  <div class="meta">
    Policy Version: <code>{html.escape(metrics.policy_version)}</code> &middot;
    Elapsed: <strong>{metrics.elapsed_seconds:.3f}s</strong> &middot;
    Batch Hash: <code>{html.escape(metrics.batch_verdict_hash[:16])}...</code>
  </div>

  <div class="grid">
    <div class="card"><div class="label">Total Calls</div><div class="value">{metrics.total_calls}</div></div>
    <div class="card"><div class="label">PASS</div><div class="value">{metrics.pass_count}</div></div>
    <div class="card"><div class="label">VIOLATION</div><div class="value">{metrics.violation_count}</div></div>
    <div class="card"><div class="label">UNVERIFIABLE</div><div class="value">{metrics.unverifiable_count}</div></div>
    <div class="card"><div class="label">95% Residual Risk Bound</div><div class="value" style="font-size:1rem;">{rb_html}</div></div>
  </div>

  <h2>Per-Rule Violation Rate</h2>
  <table>
    <thead><tr><th>Rule</th><th>Violations</th><th>Rate (% of calls)</th></tr></thead>
    <tbody>
      {''.join(rule_rows)}
    </tbody>
  </table>

  <h2>Evidence Drill-Down (Sample of {len(drilldown_rows)} Violations)</h2>
  <table>
    <thead><tr><th>Call ID</th><th>Rule</th><th>Evidence Seq</th><th>Transcript Evidence</th></tr></thead>
    <tbody>
      {''.join(drilldown_rows) if drilldown_rows else '<tr><td colspan="4">No violations detected.</td></tr>'}
    </tbody>
  </table>
</body>
</html>
"""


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
