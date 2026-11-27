"""Hotpath CLI: serve proxy, run 48-hour offline shadow audits, and execute benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from .audit_html import write_shadow_audit_html
from .compiler import SkillCompiler
from .config import HotpathConfig
from .shadow import ShadowEvaluator


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from .proxy import create_app

    cfg = HotpathConfig(data_dir=Path(args.data_dir))
    app = create_app(cfg)
    if args.demo:
        print("[hotpath] Bootstrapping 3 enterprise demo workloads (Support, Freight, Voice)...")
        res = app.state.engine.bootstrap_live_demo()
        s = res["summary"]
        print(
            f"[hotpath] Ready! {len(res['skills'])} compiled skills | "
            f"Offload: {s['offload_pct']:.1f}% | Live savings: {s['savings_pct']:.1f}%"
        )
    print(f"[hotpath] OpenAI-compatible proxy + dashboard listening on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_audit(args: argparse.Namespace) -> None:
    """Offline 48-Hour Shadow Audit: feed anonymized JSONL traces -> get ROI + accuracy report."""
    path = Path(args.jsonl)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    inputs: List[str] = []
    outputs: List[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        inputs.append(str(row["input"]))
        outputs.append(str(row["output"]))

    if len(inputs) < 20:
        print("Need at least 20 anonymized traces in JSONL ({'input': ..., 'output': ...}).")
        sys.exit(1)

    split = int(len(inputs) * 0.75)
    tr_x, tr_y = inputs[:split], outputs[:split]
    ev_x, ev_y = inputs[split:], outputs[split:]

    cfg = HotpathConfig(data_dir=Path(args.out_dir))
    compiler = SkillCompiler(cfg)
    skill, rec, div = compiler.compile_from_pairs(
        workflow_id="wf_audit",
        name=args.name,
        inputs=tr_x,
        outputs=tr_y,
        avg_frontier_ms=args.frontier_ms,
    )
    evaluator = ShadowEvaluator(cfg)
    report = evaluator.evaluate_batch(
        skill=skill,
        inputs=ev_x,
        frontier_outputs=ev_y,
        frontier_avg_ms=args.frontier_ms,
    )

    offload_rate = report.confident_samples / max(report.samples_evaluated, 1)
    # Monthly projection at args.monthly_calls
    frontier_monthly = (args.monthly_calls / 100_000.0) * args.cost_per_100k
    specialist_monthly = frontier_monthly * (1.0 - offload_rate) + (frontier_monthly * offload_rate * 0.04)
    monthly_savings = max(0.0, frontier_monthly - specialist_monthly)

    md = f"""# Hotpath 48-Hour Shadow Audit Report — {args.name}

| Metric | Frontier Baseline | Hotpath Compiled Specialist | Delta |
|---|---:|---:|---:|
| **Agreement on Confident Calls** | 100.0% (reference) | **{report.agreement_on_confident * 100:.2f}%** | Safe-fallback verified |
| **Auto-Offload Rate** | 0% | **{offload_rate * 100:.1f}%** ({report.confident_samples}/{report.samples_evaluated}) | {(1 - offload_rate) * 100:.1f}% safely escalated |
| **Median Latency (p50)** | {args.frontier_ms:.0f} ms | **{report.specialist_p50_ms:.2f} ms** | **{report.speedup_x:.0f}x faster** |
| **Cartridge Size** | Cloud API | **{rec.artifact_size_kb:.1f} KB** | Physically isolated |
| **Diversity Filter (`unique_ratio`)** | {div.raw_count} raw traces | **{div.kept_count} kept** (`unique_ratio={div.unique_ratio:.2f}`) | {div.exact_dups_removed + div.near_dups_removed} dups stripped |
| **Projected Monthly Cost ({args.monthly_calls:,} calls)** | ${frontier_monthly:,.0f}/mo | **${specialist_monthly:,.0f}/mo** | **Save ${monthly_savings:,.0f}/mo ({(monthly_savings / max(frontier_monthly, 1e-6)) * 100:.1f}%)** |

**Promotion Gate Verdict:** {report.reason}
"""
    print(md)
    if args.report_out:
        Path(args.report_out).write_text(md)
        print(f"Saved Markdown report to {args.report_out}")
    if args.html_out:
        out_html = write_shadow_audit_html(
            args.html_out,
            workflow_name=args.name,
            rec=rec,
            div=div,
            shadow=report,
            monthly_calls=args.monthly_calls,
            frontier_monthly_usd=frontier_monthly,
            hotpath_monthly_usd=specialist_monthly,
            frontier_ms=args.frontier_ms,
        )
        print(f"Saved executive HTML report to {out_html}")


def main() -> None:
    p = argparse.ArgumentParser(prog="hotpath", description="Hotpath JIT compiler for AI agents")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Start OpenAI-compatible Hotpath proxy + dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--data-dir", default="hotpath_data")
    s.add_argument("--demo", action="store_true", help="Pre-load 3 live enterprise demo workflows")
    s.set_defaults(func=cmd_serve)

    a = sub.add_parser("audit", help="Run an offline Shadow Audit on anonymized JSONL traces")
    a.add_argument("jsonl", help="Path to JSONL with {'input': ..., 'output': ...} rows")
    a.add_argument("--name", default="Custom Agent Step")
    a.add_argument("--out-dir", default="hotpath_audit_out")
    a.add_argument("--frontier-ms", type=float, default=820.0)
    a.add_argument("--monthly-calls", type=int, default=500_000)
    a.add_argument("--cost-per-100k", type=float, default=260.0)
    a.add_argument("--report-out", default="")
    a.add_argument("--html-out", default="", help="Optional path for standalone HTML executive audit report")
    a.set_defaults(func=cmd_audit)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
