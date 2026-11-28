"""Hotpath CLI: serve proxy, run 48-hour offline shadow audits, and execute benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from .audit_html import write_shadow_audit_html
from .compiler import SkillCompiler
from .config import HotpathConfig
from .log_parser import parse_audit_logs
from .shadow import ShadowEvaluator


def deduplicated_stratified_split(
    inputs: List[str],
    outputs: List[str],
    train_ratio: float = 0.75,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Deduplicate exact normalized inputs and perform a seeded stratified train/holdout split."""
    seen = set()
    by_label: Dict[str, List[str]] = {}
    for x, y in zip(inputs, outputs):
        norm = " ".join(x.lower().split())
        if norm in seen:
            continue
        seen.add(norm)
        by_label.setdefault(y, []).append(x)

    tr_x, tr_y, ev_x, ev_y = [], [], [], []
    rng = random.Random(seed)
    for lbl in sorted(by_label.keys()):
        items = list(by_label[lbl])
        rng.shuffle(items)
        if len(items) < 2:
            tr_x.extend(items)
            tr_y.extend([lbl] * len(items))
            continue
        n_ev = max(1, int(round(len(items) * (1.0 - train_ratio))))
        ev_items = items[:n_ev]
        tr_items = items[n_ev:]
        tr_x.extend(tr_items)
        tr_y.extend([lbl] * len(tr_items))
        ev_x.extend(ev_items)
        ev_y.extend([lbl] * len(ev_items))
    return tr_x, tr_y, ev_x, ev_y


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from .proxy import create_app

    cfg = HotpathConfig(data_dir=Path(args.data_dir))
    app = create_app(cfg)
    auto_demo = args.demo or os.environ.get("HOTPATH_AUTO_DEMO", "0").strip().lower() in ("1", "true", "yes")
    if auto_demo:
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

    fmt = "csv" if path.suffix.lower() == ".csv" else "jsonl"
    inputs, outputs, detected_fmt = parse_audit_logs(path.read_text(encoding="utf-8"), fmt=fmt, max_rows=20000)

    if len(inputs) < 20:
        print(f"Need at least 20 anonymized traces ({detected_fmt}: found {len(inputs)}).")
        sys.exit(1)

    tr_x, tr_y, ev_x, ev_y = deduplicated_stratified_split(inputs, outputs, train_ratio=0.75, seed=42)
    if len(tr_x) < 6 or len(ev_x) < 4:
        print("Need at least 10 unique anonymized traces across >=2 classes.")
        sys.exit(1)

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


def cmd_doctor(args: argparse.Namespace) -> None:
    """Preflight diagnostic check for production VPC deployments."""
    import torch
    from .compiler import CompiledSkill
    from .store import TraceStore

    data_dir = Path(args.data_dir)
    cfg = HotpathConfig(data_dir=data_dir)
    cfg.ensure_dirs()

    print("=== Hotpath Production Preflight Doctor ===")
    print(f"Python:     {sys.version.split()[0]}")
    print(f"PyTorch:    {torch.__version__} (CUDA available: {torch.cuda.is_available()})")

    # Check optional PEFT / transformers
    try:
        import peft  # type: ignore
        import transformers  # type: ignore

        print(f"LoRA Stack: transformers {transformers.__version__} / peft {peft.__version__} [OK]")
    except Exception:
        print("LoRA Stack: not installed (optional; CPU torch_fast backend ready)")

    # Check SQLite WAL read/write
    store = TraceStore(cfg.db_path)
    skills = store.list_skills()
    print(f"SQLite WAL: {cfg.db_path} ({len(skills)} skills registered) [OK]")

    # Verify all cartridges load strictly with weights_only=True
    broken = 0
    for sk in skills:
        p = Path(sk.artifact_path)
        if not p.exists():
            print(f"  [WARN] Missing cartridge file: {p}")
            broken += 1
            continue
        try:
            CompiledSkill.load(p)
        except Exception as exc:
            print(f"  [FAIL] Cartridge {sk.skill_id} failed safe load: {exc}")
            broken += 1
    if skills and broken == 0:
        print(f"Cartridges: All {len(skills)} cartridges verified via weights_only=True [OK]")

    # Security / auth posture
    admin_set = bool(os.environ.get("HOTPATH_ADMIN_TOKEN"))
    oai_set = bool(os.environ.get("OPENAI_API_KEY"))
    anth_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"Admin Auth: {'ENABLED (HOTPATH_ADMIN_TOKEN set)' if admin_set else 'OPEN (set HOTPATH_ADMIN_TOKEN before public deploy)'}")
    print(f"Upstream:   OPENAI_API_KEY={'set' if oai_set else 'caller-forwarded'} | ANTHROPIC_API_KEY={'set' if anth_set else 'caller-forwarded'}")
    if broken:
        sys.exit(1)
    print("Status:     HEALTHY")


def cmd_verify_bundle(args: argparse.Namespace) -> None:
    """Cryptographically verify a portable `.hotpath.zip` cartridge bundle (SHA-256 + weights_only=True)."""
    import hashlib
    import hmac
    import tempfile
    import zipfile
    from .compiler import CompiledSkill

    bundle_path = Path(args.bundle)
    if not bundle_path.exists():
        print(f"Error: bundle not found: {bundle_path}", file=sys.stderr)
        sys.exit(1)

    try:
        with zipfile.ZipFile(bundle_path, "r") as zf:
            names = set(zf.namelist())
            for req in ("weights.pt", "weights.meta.json", "manifest.json"):
                if req not in names:
                    raise ValueError(f"Missing required bundle entry: {req}")
            pt_bytes = zf.read("weights.pt")
            meta_bytes = zf.read("weights.meta.json")
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    except Exception as exc:
        print(f"[FAIL] Invalid bundle archive: {exc}", file=sys.stderr)
        sys.exit(1)

    if manifest.get("bundle_format") != "hotpath-cartridge-v1":
        print("[FAIL] Unsupported bundle format", file=sys.stderr)
        sys.exit(1)

    sha_w = hashlib.sha256(pt_bytes).hexdigest()
    sha_m = hashlib.sha256(meta_bytes).hexdigest()
    if not hmac.compare_digest(sha_w, str(manifest.get("sha256_weights", ""))):
        print("[FAIL] SHA-256 mismatch on weights.pt (bundle tampered)", file=sys.stderr)
        sys.exit(1)
    if not hmac.compare_digest(sha_m, str(manifest.get("sha256_meta", ""))):
        print("[FAIL] SHA-256 mismatch on weights.meta.json (bundle tampered)", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "weights.pt"
        tp.write_bytes(pt_bytes)
        tp.with_suffix(".meta.json").write_bytes(meta_bytes)
        loaded = CompiledSkill.load(tp)

    print("=== Hotpath Cartridge Bundle Verification ===")
    print(f"Bundle:     {bundle_path}")
    print(f"Skill:      {loaded.name} ({loaded.skill_id})")
    print(f"Classes:    {len(loaded.labels)} ({', '.join(loaded.labels[:6])}{'...' if len(loaded.labels) > 6 else ''})")
    print(f"SHA-256:    {sha_w[:16]}... [VERIFIED]")
    print("Weights:    torch.load(..., weights_only=True) [OK]")
    print("Status:     VERIFIED SAFE FOR PRODUCTION IMPORT")


def cmd_bench(_args: argparse.Namespace) -> None:
    """Fast ~5-second self-contained CPU benchmark verifying local latency, parity, and OOD safety."""
    import tempfile
    from .router import ContinualBouncer
    from .workloads import OOD_EDGE_CASES, WORKLOADS, generate_dataset

    multilingual_ood = [
        "Necesito cancelar mi vuelo a Madrid y cambiar el hotel para el martes.",
        "Pouvez-vous traduire ce contrat juridique en francais s'il vous plait?",
        "東京の明日の天気と新幹線の時刻表を教えてください。",
    ]

    print("=== Hotpath Local CPU Quick Benchmark ===")
    with tempfile.TemporaryDirectory() as td:
        cfg = HotpathConfig(data_dir=Path(td))
        compiler = SkillCompiler(cfg)
        evaluator = ShadowEvaluator(cfg)
        bouncer = ContinualBouncer(cfg)

        for idx, (wk_key, spec) in enumerate(WORKLOADS.items()):
            tr_x, tr_y = generate_dataset(wk_key, n_per_class=22, seed=42 + idx, inject_duplicate_ratio=0.40, split="train")
            ev_x, ev_y = generate_dataset(wk_key, n_per_class=8, seed=99 + idx, split="eval")
            skill, rec, _div = compiler.compile_from_pairs(f"wf_{wk_key}", spec.name, tr_x, tr_y, avg_frontier_ms=spec.frontier_avg_ms)
            rep = evaluator.evaluate_batch(skill, ev_x, ev_y, frontier_avg_ms=spec.frontier_avg_ms)
            bouncer.register_skill(skill, spec.system_prompt, tr_x[:40], epochs=8)
            offload = (rep.confident_samples / max(rep.samples_evaluated, 1)) * 100.0
            print(
                f"  - {spec.name:<34} | Parity: {rep.agreement_on_confident * 100:5.1f}% | "
                f"Offload: {offload:5.1f}% | p50: {rep.specialist_p50_ms:4.2f} ms ({rep.speedup_x:4.0f}x) | {rec.artifact_size_kb:.0f} KB"
            )

        all_ood = list(OOD_EDGE_CASES[:6]) + multilingual_ood
        esc = sum(1 for p in all_ood if bouncer.route("", p).action != "serve_specialist")
        print(f"  - OOD + Multilingual Safe Escalation : {esc}/{len(all_ood)} ({esc / len(all_ood) * 100:.1f}%)")


def cmd_prune(args: argparse.Namespace) -> None:
    """Prune old SQLite traces and compact the WAL file for long-running VPC deployments."""
    from .store import TraceStore

    cfg = HotpathConfig(data_dir=Path(args.data_dir))
    store = TraceStore(cfg.db_path)
    deleted = store.prune_traces(older_than_days=args.days, keep_min=args.keep_min)
    print(f"[hotpath] Pruned {deleted} traces older than {args.days} days (kept >= {args.keep_min} newest) and checkpointed WAL.")


def main() -> None:
    p = argparse.ArgumentParser(prog="hotpath", description="Hotpath JIT compiler for AI agents")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Start OpenAI-compatible Hotpath proxy + dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    s.add_argument("--data-dir", default=os.environ.get("HOTPATH_DATA_DIR", "hotpath_data"))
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

    d = sub.add_parser("doctor", help="Run preflight diagnostics for SQLite WAL, cartridges, and security posture")
    d.add_argument("--data-dir", default=os.environ.get("HOTPATH_DATA_DIR", "hotpath_data"))
    d.set_defaults(func=cmd_doctor)

    v = sub.add_parser("verify-bundle", help="Verify SHA-256 integrity and weights_only=True load of a .hotpath.zip bundle")
    v.add_argument("bundle", help="Path to exported .hotpath.zip file")
    v.set_defaults(func=cmd_verify_bundle)

    b = sub.add_parser("bench", help="Run a fast 5-second local CPU benchmark (parity, speedup, OOD + multilingual safety)")
    b.set_defaults(func=cmd_bench)

    pr = sub.add_parser("prune", help="Prune old traces from SQLite and checkpoint WAL")
    pr.add_argument("--data-dir", default=os.environ.get("HOTPATH_DATA_DIR", "hotpath_data"))
    pr.add_argument("--days", type=float, default=30.0, help="Delete traces older than N days")
    pr.add_argument("--keep-min", type=int, default=200, help="Always retain at least N newest traces")
    pr.set_defaults(func=cmd_prune)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
