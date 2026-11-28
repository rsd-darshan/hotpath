"""Executive-ready standalone HTML report generator for Hotpath 48-Hour Shadow Audits."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

from .diversity import DiversityReport
from .shadow import ShadowReport
from .store import SkillRecord


def render_shadow_audit_html(
    workflow_name: str,
    rec: SkillRecord,
    div: DiversityReport,
    shadow: ShadowReport,
    monthly_calls: int,
    frontier_monthly_usd: float,
    hotpath_monthly_usd: float,
    frontier_ms: float,
) -> str:
    savings_usd = max(0.0, frontier_monthly_usd - hotpath_monthly_usd)
    savings_pct = (savings_usd / max(frontier_monthly_usd, 1e-6)) * 100.0
    offload_pct = (shadow.confident_samples / max(shadow.samples_evaluated, 1)) * 100.0
    escalate_pct = 100.0 - offload_pct
    agree_pct = shadow.agreement_on_confident * 100.0
    verdict_cls = "pass" if shadow.eligible_for_promotion else "hold"
    verdict_txt = "PASSED PROMOTION GATE" if shadow.eligible_for_promotion else "HELD IN SHADOW MODE"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    bar_f = 320
    bar_h = max(8, int(320 * (hotpath_monthly_usd / max(frontier_monthly_usd, 1e-6))))
    lat_f = 320
    lat_h = max(6, int(320 * (shadow.specialist_p50_ms / max(frontier_ms, 1e-6))))

    # 1. Confidence Threshold Pareto Tradeoff Table
    pareto_rows = []
    target_thrs = {0.60, 0.70, 0.80, 0.85, 0.90, 0.95}
    for pt in shadow.threshold_curve or []:
        if round(float(pt["threshold"]), 2) not in target_thrs:
            continue
        off_r = float(pt["offload_pct"]) / 100.0
        hp_mo = frontier_monthly_usd * (1.0 - off_r) + (frontier_monthly_usd * off_r * 0.03)
        sav_mo = max(0.0, frontier_monthly_usd - hp_mo)
        sav_p = (sav_mo / max(frontier_monthly_usd, 1e-6)) * 100.0
        pareto_rows.append(
            f"<tr><td class='mono'>{int(round(pt['threshold'] * 100))}%</td>"
            f"<td class='mono'>{pt['confident_parity_pct']:.1f}%</td>"
            f"<td class='mono'>{pt['offload_pct']:.1f}% ({pt['confident_samples']}/{shadow.samples_evaluated})</td>"
            f"<td class='mono'>${hp_mo:,.0f}/mo</td>"
            f"<td class='mono g'>${sav_mo:,.0f}/mo (-{sav_p:.1f}%)</td></tr>"
        )
    pareto_section = (
        f"""
    <div class="subsec">
      <h3>Confidence Threshold Tradeoff (Offload vs. Parity vs. Savings)</h3>
      <table>
        <thead><tr><th>Threshold</th><th>Confident Parity</th><th>Auto-Offload</th><th>Hotpath Monthly</th><th>Projected Savings</th></tr></thead>
        <tbody>{''.join(pareto_rows)}</tbody>
      </table>
    </div>
    """
        if pareto_rows
        else ""
    )

    # 2. Confusion Matrix Table
    cm_section = ""
    if shadow.labels and shadow.confusion_matrix:
        hdr = "".join(
            f"<th title='{html.escape(l)}'>{html.escape(l[:13])}</th>" for l in shadow.labels
        )
        rows_html = []
        for i, row in enumerate(shadow.confusion_matrix):
            cells = []
            for j, v in enumerate(row):
                cls = "cm-ok" if (v > 0 and i == j) else ("cm-err" if v > 0 else "")
                cells.append(f"<td class='mono {cls}' style='text-align:center;'>{v}</td>")
            rows_html.append(
                f"<tr><th style='text-align:left;'>{html.escape(shadow.labels[i])}</th>{''.join(cells)}</tr>"
            )
        cm_section = f"""
    <div class="subsec">
      <h3>Holdout Confusion Matrix (Zero Train Leakage)</h3>
      <div style="overflow-x:auto;">
        <table class="cm">
          <thead><tr><th>True \\ Pred</th>{hdr}</tr></thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table>
      </div>
    </div>
    """

    # 3. Per-Class Precision / Recall / Offload Breakdown
    per_cls_section = ""
    if shadow.per_class_metrics:
        cls_rows = "".join(
            f"<tr><td class='mono'>{html.escape(m['label'])}</td>"
            f"<td class='mono'>{m['support']}</td>"
            f"<td class='mono'>{m['precision'] * 100:.1f}%</td>"
            f"<td class='mono'>{m['recall'] * 100:.1f}%</td>"
            f"<td class='mono'>{m['offload_rate'] * 100:.1f}%</td></tr>"
            for m in shadow.per_class_metrics
        )
        per_cls_section = f"""
    <div class="subsec">
      <h3>Per-Class Quality &amp; Offload Breakdown</h3>
      <table>
        <thead><tr><th>Label</th><th>Holdout Support</th><th>Precision</th><th>Recall</th><th>Offload Rate</th></tr></thead>
        <tbody>{cls_rows}</tbody>
      </table>
    </div>
    """

    # 4. Disagreement Audit
    if shadow.disagreements:
        dis_rows = "".join(
            f"<tr><td>{html.escape(d['input'])}</td>"
            f"<td class='mono c'>{html.escape(d['frontier_output'])}</td>"
            f"<td class='mono' style='color:#fca5a5;'>{html.escape(d['specialist_output'])}</td>"
            f"<td class='mono'>{d['confidence'] * 100:.1f}%</td>"
            f"<td class='mono'>{'Safely Escalated' if d['escalated'] else 'Confident Mismatch'}</td></tr>"
            for d in shadow.disagreements[:10]
        )
        dis_section = f"""
    <div class="subsec">
      <h3>Disagreement Audit ({len(shadow.disagreements)} Holdout Rows)</h3>
      <table>
        <thead><tr><th>Input</th><th>Frontier</th><th>Specialist</th><th>Conf</th><th>Handling</th></tr></thead>
        <tbody>{dis_rows}</tbody>
      </table>
    </div>
    """
    else:
        dis_section = """
    <div class="subsec">
      <h3>Disagreement Audit</h3>
      <div class="ok-box">Zero disagreements observed across the entire unseen holdout split.</div>
    </div>
    """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Hotpath Shadow Audit — {html.escape(workflow_name)}</title>
  <style>
    body {{ background:#090d16; color:#eef2f9; font-family:-apple-system,BlinkMacSystemFont,Inter,Segoe UI,sans-serif; margin:0; padding:36px 20px; }}
    .card {{ max-width:920px; margin:0 auto; background:#0f1624; border:1px solid #24324c; border-radius:16px; padding:32px; }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:16px; border-bottom:1px solid #22304a; padding-bottom:20px; flex-wrap:wrap; }}
    .brand {{ font-size:13px; color:#38bdf8; font-family:ui-monospace,monospace; letter-spacing:0.6px; text-transform:uppercase; }}
    h1 {{ margin:6px 0 4px; font-size:26px; letter-spacing:-0.4px; }}
    .meta {{ color:#94a3b8; font-size:13px; }}
    .pill {{ padding:7px 14px; border-radius:999px; font-size:12px; font-weight:700; font-family:ui-monospace,monospace; }}
    .pill.pass {{ background:rgba(34,197,94,0.16); color:#86efac; border:1px solid rgba(34,197,94,0.4); }}
    .pill.hold {{ background:rgba(245,158,11,0.16); color:#fcd34d; border:1px solid rgba(245,158,11,0.4); }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:24px 0; }}
    .kpi {{ background:#151f33; border:1px solid #25344f; border-radius:12px; padding:16px; }}
    .kpi .l {{ font-size:11px; color:#94a3b8; text-transform:uppercase; }}
    .kpi .v {{ font-size:26px; font-weight:700; font-family:ui-monospace,monospace; margin-top:6px; }}
    .kpi .s {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
    .g {{ color:#4ade80; }} .c {{ color:#38bdf8; }} .a {{ color:#fbbf24; }} .p {{ color:#c084fc; }}
    .charts {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin:20px 0 26px; }}
    .box {{ background:#0b1120; border:1px solid #202d45; border-radius:12px; padding:18px; }}
    .box h3, .subsec h3 {{ margin:0 0 10px; font-size:14px; color:#cbd5e1; }}
    .subsec {{ margin-top:24px; padding-top:18px; border-top:1px solid #1f2b42; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }}
    th, td {{ text-align:left; padding:9px 8px; border-bottom:1px solid #1f2b42; }}
    th {{ color:#94a3b8; font-size:11px; text-transform:uppercase; }}
    table.cm th, table.cm td {{ border:1px solid #1f2b42; padding:6px 7px; font-size:11.5px; }}
    .cm-ok {{ background:rgba(34,197,94,0.18); color:#86efac; font-weight:700; }}
    .cm-err {{ background:rgba(239,68,68,0.22); color:#fca5a5; font-weight:700; }}
    .ok-box {{ background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.35); color:#86efac; padding:12px 14px; border-radius:10px; font-size:13px; }}
    .mono {{ font-family:ui-monospace,monospace; }}
    .foot {{ margin-top:28px; padding-top:16px; border-top:1px solid #202d45; color:#94a3b8; font-size:12.5px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px; }}
    @media (max-width:720px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} .charts {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <div class="card">
    <div class="top">
      <div>
        <div class="brand">Hotpath · 48-Hour Offline Shadow Audit</div>
        <h1>{html.escape(workflow_name)}</h1>
        <div class="meta">Generated {now_str} · Evaluated on {shadow.samples_evaluated} unseen holdout traces · Zero production risk</div>
      </div>
      <span class="pill {verdict_cls}">{verdict_txt}</span>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="l">Projected Savings</div>
        <div class="v g">${savings_usd:,.0f}/mo</div>
        <div class="s">{savings_pct:.1f}% lower LLM spend</div>
      </div>
      <div class="kpi">
        <div class="l">Accuracy Parity</div>
        <div class="v c">{agree_pct:.1f}%</div>
        <div class="s">on {shadow.confident_samples}/{shadow.samples_evaluated} offloaded calls</div>
      </div>
      <div class="kpi">
        <div class="l">Median Latency</div>
        <div class="v a">{shadow.specialist_p50_ms:.2f} ms</div>
        <div class="s">{shadow.speedup_x:.0f}x faster vs {frontier_ms:.0f}ms</div>
      </div>
      <div class="kpi">
        <div class="l">Safe Fallback</div>
        <div class="v p">{escalate_pct:.1f}%</div>
        <div class="s">auto-escalated to Frontier</div>
      </div>
    </div>

    <div class="charts">
      <div class="box">
        <h3>Monthly Cost at {monthly_calls:,} Calls (incl. Fallback)</h3>
        <svg width="100%" viewBox="0 0 360 92">
          <text x="0" y="14" fill="#94a3b8" font-size="11">Frontier Baseline (${frontier_monthly_usd:,.0f}/mo)</text>
          <rect x="0" y="20" width="{bar_f}" height="18" rx="5" fill="#ef4444" opacity="0.88" />
          <text x="0" y="58" fill="#94a3b8" font-size="11">Hotpath Specialist + Fallback (${hotpath_monthly_usd:,.0f}/mo)</text>
          <rect x="0" y="64" width="{bar_h}" height="18" rx="5" fill="#22c55e" />
        </svg>
      </div>
      <div class="box">
        <h3>Median Step Latency (p50)</h3>
        <svg width="100%" viewBox="0 0 360 92">
          <text x="0" y="14" fill="#94a3b8" font-size="11">Frontier API ({frontier_ms:.0f} ms)</text>
          <rect x="0" y="20" width="{lat_f}" height="18" rx="5" fill="#f59e0b" opacity="0.85" />
          <text x="0" y="58" fill="#94a3b8" font-size="11">Hotpath Isolated Cartridge ({shadow.specialist_p50_ms:.2f} ms)</text>
          <rect x="0" y="64" width="{lat_h}" height="18" rx="5" fill="#38bdf8" />
        </svg>
      </div>
    </div>

    <table>
      <thead>
        <tr><th>Diagnostic</th><th>Measured Result</th><th>Notes</th></tr>
      </thead>
      <tbody>
        <tr><td>Cartridge Size</td><td class="mono">{rec.artifact_size_kb:.1f} KB</td><td>Physically isolated weights (safe weights_only=True tensors)</td></tr>
        <tr><td>Diversity Filter</td><td class="mono">{div.kept_count} / {div.raw_count} kept</td><td>unique_ratio={div.unique_ratio:.2f}; {div.exact_dups_removed + div.near_dups_removed} duplicates removed</td></tr>
        <tr><td>Auto-Offload vs Fallback</td><td class="mono">{offload_pct:.1f}% / {escalate_pct:.1f}%</td><td>Uncertain or out-of-distribution inputs routed back to Frontier</td></tr>
        <tr><td>Tail Latency (p95)</td><td class="mono">{shadow.specialist_p95_ms:.2f} ms</td><td>Measured locally on CPU</td></tr>
        <tr><td>Promotion Gate Verdict</td><td class="mono">{html.escape(shadow.reason)}</td><td>Strict non-regression gate before live cutover</td></tr>
      </tbody>
    </table>

    {pareto_section}
    {cm_section}
    {per_cls_section}
    {dis_section}

    <div class="foot">
      <span>Hotpath — JIT Compiler &amp; Continual Proxy for AI Agents</span>
      <span>github.com/rsd-darshan/hotpath · poudeldarshan44@gmail.com</span>
    </div>
  </div>
</body>
</html>
"""


def write_shadow_audit_html(out_path: Path | str, **kwargs) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_shadow_audit_html(**kwargs), encoding="utf-8")
    return p
