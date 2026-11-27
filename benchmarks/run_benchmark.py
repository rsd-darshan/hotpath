#!/usr/bin/env python3
"""Reproducible Hotpath Benchmark Suite.

Evaluates:
1. End-to-end compilation, diversity filtering, accuracy, latency, and cost savings
   across 3 realistic enterprise agent workloads (Support, Freight, Voice).
2. Out-of-distribution (OOD) safety escalation rate on tricky off-topic inputs.
3. Sequential continual-router forgetting benchmark across 5 seeds comparing:
   - Naive Sequential AdamW
   - Coupled Loss-Fisher under AdamW
   - Hotpath Clamped Decoupled Post-Step Fisher

Saves JSON results and publication-grade PNG chart to benchmarks/results/.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotpath.compiler import SkillCompiler
from hotpath.config import HotpathConfig
from hotpath.fisher import ClampedDecoupledFisher
from hotpath.router import ContinualBouncer
from hotpath.shadow import ShadowEvaluator
from hotpath.store import compute_workflow_signature
from hotpath.workloads import OOD_EDGE_CASES, WORKLOADS, generate_dataset


def run_workload_benchmarks(tmp_dir: Path) -> Dict:
    cfg = HotpathConfig(data_dir=tmp_dir / "bench_data")
    compiler = SkillCompiler(cfg)
    evaluator = ShadowEvaluator(cfg)
    bouncer = ContinualBouncer(cfg)

    per_workload = []
    for idx, (wk_key, spec) in enumerate(WORKLOADS.items()):
        wf_id = compute_workflow_signature(spec.system_prompt, wk_key)
        # Train traces with realistic 50% skewed duplicate noise (train templates only)
        tr_x, tr_y = generate_dataset(wk_key, n_per_class=32, seed=42 + idx, inject_duplicate_ratio=0.50, split="train")
        # Held-out evaluation traces (COMPLETELY UNSEEN phrasing templates!)
        ev_x, ev_y = generate_dataset(wk_key, n_per_class=20, seed=500 + idx, inject_duplicate_ratio=0.0, split="eval")

        skill, rec, div = compiler.compile_from_pairs(
            workflow_id=wf_id,
            name=spec.name,
            inputs=tr_x,
            outputs=tr_y,
            avg_frontier_ms=spec.frontier_avg_ms,
        )
        bouncer.register_skill(skill, spec.system_prompt, tr_x[:50])
        shadow = evaluator.evaluate_batch(
            skill=skill,
            inputs=ev_x,
            frontier_outputs=ev_y,
            frontier_avg_ms=spec.frontier_avg_ms,
        )

        # Cost per 100k steps (including escalated fallback calls!)
        f_price = cfg.price_for(spec.frontier_model)
        s_price = cfg.price_for("hotpath-specialist")
        per_call_f = f_price.estimate_usd(spec.prompt_tokens_avg, spec.completion_tokens_avg)
        per_call_s = s_price.estimate_usd(spec.prompt_tokens_avg, spec.completion_tokens_avg)
        offload_rate = shadow.confident_samples / max(shadow.samples_evaluated, 1)

        cost_frontier_100k = per_call_f * 100_000
        cost_hotpath_100k = (
            offload_rate * per_call_s + (1.0 - offload_rate) * per_call_f
        ) * 100_000
        cost_reduction_pct = (1.0 - cost_hotpath_100k / cost_frontier_100k) * 100.0

        # Effective latency blending specialist + fallback
        effective_p50_ms = shadow.specialist_p50_ms if offload_rate >= 0.5 else spec.frontier_avg_ms
        effective_mean_ms = offload_rate * shadow.specialist_p50_ms + (1.0 - offload_rate) * spec.frontier_avg_ms

        per_workload.append(
            {
                "key": wk_key,
                "name": spec.name,
                "frontier_model": spec.frontier_model,
                "raw_traces": div.raw_count,
                "kept_traces": div.kept_count,
                "unique_ratio": div.unique_ratio,
                "dups_stripped": div.exact_dups_removed + div.near_dups_removed,
                "artifact_size_kb": rec.artifact_size_kb,
                "eval_samples": shadow.samples_evaluated,
                "confident_samples": shadow.confident_samples,
                "offload_rate_pct": round(offload_rate * 100.0, 2),
                "agreement_on_confident_pct": round(shadow.agreement_on_confident * 100.0, 2),
                "overall_exact_agreement_pct": round(shadow.overall_exact_agreement * 100.0, 2),
                "frontier_avg_ms": spec.frontier_avg_ms,
                "specialist_p50_ms": shadow.specialist_p50_ms,
                "specialist_p95_ms": shadow.specialist_p95_ms,
                "effective_mean_ms": round(effective_mean_ms, 2),
                "speedup_x": round(spec.frontier_avg_ms / max(effective_p50_ms, 0.05), 1),
                "cost_frontier_per_100k_usd": round(cost_frontier_100k, 2),
                "cost_hotpath_per_100k_usd": round(cost_hotpath_100k, 2),
                "cost_reduction_pct": round(cost_reduction_pct, 2),
                "promotion_passed": shadow.eligible_for_promotion,
            }
        )

    # OOD Safety Escalation Test across all 12 out-of-distribution edge cases
    ood_escalated = 0
    ood_details = []
    sup_spec = WORKLOADS["support_triage"]
    for prompt in OOD_EDGE_CASES:
        dec = bouncer.route(system_prompt=sup_spec.system_prompt, user_input=prompt)
        safe = dec.action != "serve_specialist"
        if safe:
            ood_escalated += 1
        ood_details.append(
            {
                "input": prompt[:72],
                "action": dec.action,
                "confidence": dec.specialist_confidence,
                "ood_cosine": dec.ood_cosine,
            }
        )

    return {
        "workloads": per_workload,
        "aggregate": {
            "mean_agreement_on_confident_pct": round(
                float(np.mean([w["agreement_on_confident_pct"] for w in per_workload])), 2
            ),
            "mean_offload_rate_pct": round(
                float(np.mean([w["offload_rate_pct"] for w in per_workload])), 2
            ),
            "mean_specialist_p50_ms": round(
                float(np.mean([w["specialist_p50_ms"] for w in per_workload])), 3
            ),
            "mean_frontier_ms": round(
                float(np.mean([w["frontier_avg_ms"] for w in per_workload])), 1
            ),
            "mean_cost_reduction_pct": round(
                float(np.mean([w["cost_reduction_pct"] for w in per_workload])), 2
            ),
            "ood_safe_escalation_pct": round((ood_escalated / len(OOD_EDGE_CASES)) * 100.0, 2),
            "ood_escalated": ood_escalated,
            "ood_total": len(OOD_EDGE_CASES),
        },
        "ood_samples": ood_details,
    }


def run_continual_router_benchmark(seeds: List[int] = [42, 123, 999, 7, 2024]) -> Dict:
    """Compare sequential task-incremental routing under AdamW (zero replay buffer)
    under realistic representation conflict (compact shared bottleneck + sequential tasks):
    1. Naive Sequential AdamW
    2. Coupled Loss-Fisher under AdamW (demonstrating AdamW second-moment neutralization)
    3. Hotpath Clamped Decoupled Post-Step Fisher
    """
    # Construct 3 sequential overlapping-feature routing tasks (simulating a router whose
    # shared encoder must learn new decision boundaries every sprint without overwriting old ones)
    rng_data = torch.Generator().manual_seed(2026)
    in_dim = 64
    n_classes = 4
    shared_basis = torch.randn(in_dim, in_dim, generator=rng_data) * 0.6

    datasets = []
    for t in range(3):
        # Task-specific class prototypes sharing overlapping subspace (hard interference!)
        protos = torch.randn(n_classes, in_dim, generator=rng_data)
        protos = F.normalize(protos @ shared_basis, dim=-1) * 1.4
        X_tr_list, y_tr_list, X_ev_list, y_ev_list = [], [], [], []
        for c in range(n_classes):
            X_tr_list.append(protos[c] + 0.55 * torch.randn(45, in_dim, generator=rng_data))
            y_tr_list.append(torch.full((45,), c, dtype=torch.long))
            X_ev_list.append(protos[c] + 0.55 * torch.randn(25, in_dim, generator=rng_data))
            y_ev_list.append(torch.full((25,), c, dtype=torch.long))
        datasets.append(
            (
                torch.cat(X_tr_list, dim=0),
                torch.cat(y_tr_list, dim=0),
                torch.cat(X_ev_list, dim=0),
                torch.cat(y_ev_list, dim=0),
                n_classes,
            )
        )

    class SharedMultiHeadRouter(nn.Module):
        def __init__(self, in_dim: int = 64, hid: int = 24, n_tasks: int = 3, n_classes: int = 4):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hid),
                nn.LayerNorm(hid),
                nn.GELU(),
                nn.Linear(hid, hid),
                nn.LayerNorm(hid),
                nn.GELU(),
            )
            self.heads = nn.ModuleList([nn.Linear(hid, n_classes) for _ in range(n_tasks)])
            self.active_task = 0

        def forward(self, x: torch.Tensor, task_id: int | None = None) -> torch.Tensor:
            t = self.active_task if task_id is None else task_id
            return self.heads[t](self.encoder(x))

    methods = ["naive_adamw", "coupled_fisher_adamw", "hotpath_decoupled_fisher"]
    raw_results: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}

    for seed in seeds:
        for method in methods:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = SharedMultiHeadRouter()
            fisher_decoupled = ClampedDecoupledFisher(fisher_lambda=180.0, max_pull=0.92)
            coupled_anchors = []
            lr = 1.5e-2

            acc_mat = np.zeros((3, 3), dtype=np.float64)

            for t, (X_tr, y_tr, _, _, _) in enumerate(datasets):
                model.active_task = t
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
                model.train()
                for _ in range(28):
                    perm = torch.randperm(X_tr.shape[0])
                    for start in range(0, X_tr.shape[0], 32):
                        idx = perm[start : start + 32]
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(X_tr[idx], t), y_tr[idx])
                        if method == "coupled_fisher_adamw" and coupled_anchors:
                            ewc_pen = torch.tensor(0.0)
                            pmap = dict(model.named_parameters())
                            for snap, fish in coupled_anchors:
                                for name, s_val in snap.items():
                                    ewc_pen = ewc_pen + (fish[name] * (pmap[name] - s_val).pow(2)).sum()
                            loss = loss + 0.5 * 180.0 * ewc_pen
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        if method == "hotpath_decoupled_fisher":
                            fisher_decoupled.post_step(model, lr=lr)

                if method == "hotpath_decoupled_fisher" and t < 2:
                    fisher_decoupled.consolidate(model, [(X_tr, y_tr)], param_prefix_filter=("encoder",))
                elif method == "coupled_fisher_adamw" and t < 2:
                    tmp_f = ClampedDecoupledFisher()
                    tmp_f.consolidate(model, [(X_tr, y_tr)], param_prefix_filter=("encoder",))
                    coupled_anchors.append(tmp_f._anchors[0])

                model.eval()
                with torch.no_grad():
                    for j in range(t + 1):
                        _, _, X_ev, y_ev, _ = datasets[j]
                        preds = model(X_ev, j).argmax(dim=-1)
                        acc_mat[t, j] = float((preds == y_ev).float().mean().item())

            avg_acc = float(acc_mat[2, :].mean())
            task0_retention = float(acc_mat[2, 0])
            forgetting = float(np.mean([acc_mat[j, j] - acc_mat[2, j] for j in range(2)]))
            raw_results[method].append(
                {
                    "avg_acc": avg_acc,
                    "task0_retention": task0_retention,
                    "forgetting": forgetting,
                }
            )

    summary = {}
    for m, rows in raw_results.items():
        summary[m] = {
            "avg_acc_mean": round(float(np.mean([r["avg_acc"] for r in rows])) * 100.0, 2),
            "avg_acc_std": round(float(np.std([r["avg_acc"] for r in rows])) * 100.0, 2),
            "task0_retention_mean": round(float(np.mean([r["task0_retention"] for r in rows])) * 100.0, 2),
            "forgetting_mean": round(float(np.mean([r["forgetting"] for r in rows])) * 100.0, 2),
            "forgetting_std": round(float(np.std([r["forgetting"] for r in rows])) * 100.0, 2),
        }
    return {"seeds": seeds, "summary": summary}


def generate_charts(bench: Dict, cl: Dict, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes:
        ax.set_facecolor("#111827")
        for spine in ax.spines.values():
            spine.set_color("#273244")

    wls = bench["workloads"]
    names = ["Support\nTriage", "Freight\nRouter", "Voice\nRouter"]
    x = np.arange(len(names))
    w = 0.36

    # Panel 1: Cost per 100k steps
    ax = axes[0]
    f_costs = [r["cost_frontier_per_100k_usd"] for r in wls]
    h_costs = [r["cost_hotpath_per_100k_usd"] for r in wls]
    b1 = ax.bar(x - w / 2, f_costs, w, label="Frontier (GPT/Claude)", color="#ef4444", alpha=0.88)
    b2 = ax.bar(x + w / 2, h_costs, w, label="Hotpath (Incl. Fallback)", color="#22c55e", alpha=0.92)
    ax.set_title("Cost per 100k Agent Steps (USD)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("USD ($)")
    ax.legend(frameon=False, fontsize=8)
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"${bar.get_height():.0f}", ha="center", fontsize=8, color="#fca5a5")
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"${bar.get_height():.0f}", ha="center", fontsize=8, color="#86efac")

    # Panel 2: Agreement & OOD Safety
    ax = axes[1]
    agrees = [r["agreement_on_confident_pct"] for r in wls] + [bench["aggregate"]["ood_safe_escalation_pct"]]
    labels2 = ["Support\nParity", "Freight\nParity", "Voice\nParity", "OOD Safe\nEscalation"]
    colors2 = ["#38bdf8", "#38bdf8", "#38bdf8", "#a855f7"]
    bars = ax.bar(np.arange(4), agrees, 0.55, color=colors2, alpha=0.9)
    ax.set_ylim(0, 112)
    ax.axhline(96, color="#22c55e", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title("Accuracy Parity & OOD Safety (%)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels2, fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    # Panel 3: Sequential Continual Router (5 seeds)
    ax = axes[2]
    cs = cl["summary"]
    m_labels = ["Naive\nAdamW", "Coupled\nFisher", "Hotpath\nDecoupled"]
    fgt = [
        cs["naive_adamw"]["forgetting_mean"],
        cs["coupled_fisher_adamw"]["forgetting_mean"],
        cs["hotpath_decoupled_fisher"]["forgetting_mean"],
    ]
    t0_ret = [
        cs["naive_adamw"]["task0_retention_mean"],
        cs["coupled_fisher_adamw"]["task0_retention_mean"],
        cs["hotpath_decoupled_fisher"]["task0_retention_mean"],
    ]
    x3 = np.arange(3)
    ax.bar(x3 - w / 2, t0_ret, w, label="Task-1 Retention (%)", color="#38bdf8", alpha=0.9)
    ax.bar(x3 + w / 2, fgt, w, label="Forgetting Drop (%)", color="#f97316", alpha=0.9)
    ax.set_ylim(0, 112)
    ax.set_title("Continual Router (3 Tasks, 5 Seeds, No Replay)", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xticks(x3)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel("Percentage (%)")
    ax.legend(frameon=False, fontsize=8)
    for i, (r_val, f_val) in enumerate(zip(t0_ret, fgt)):
        ax.text(i - w / 2, r_val + 2, f"{r_val:.1f}%", ha="center", fontsize=8, color="#7dd3fc")
        ax.text(i + w / 2, f_val + 2, f"{f_val:.1f}%", ha="center", fontsize=8, color="#fdba74")

    plt.tight_layout(pad=1.6)
    plt.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        bench = run_workload_benchmarks(Path(td))
    cl = run_continual_router_benchmark()

    full = {"workload_benchmark": bench, "continual_router_benchmark": cl}
    out_json = out_dir / "benchmark_results.json"
    out_json.write_text(json.dumps(full, indent=2))
    out_png = out_dir / "hotpath_benchmark.png"
    generate_charts(bench, cl, out_png)

    print("\n=== HOTPATH WORKLOAD BENCHMARK ===")
    for w in bench["workloads"]:
        print(
            f"  {w['name']:32s} | Parity: {w['agreement_on_confident_pct']:5.1f}% | "
            f"Offload: {w['offload_rate_pct']:5.1f}% | p50: {w['specialist_p50_ms']:5.2f}ms "
            f"({w['speedup_x']:5.0f}x) | Cost/100k: ${w['cost_frontier_per_100k_usd']:.0f} -> "
            f"${w['cost_hotpath_per_100k_usd']:.0f} (-{w['cost_reduction_pct']:.1f}%) | "
            f"Cartridge: {w['artifact_size_kb']:.0f}KB"
        )
    agg = bench["aggregate"]
    print(
        f"  AGGREGATE -> Parity: {agg['mean_agreement_on_confident_pct']}% | "
        f"Offload: {agg['mean_offload_rate_pct']}% | Cost Cut: -{agg['mean_cost_reduction_pct']}% | "
        f"OOD Safe Escalation: {agg['ood_safe_escalation_pct']}% ({agg['ood_escalated']}/{agg['ood_total']})"
    )

    print("\n=== CONTINUAL ROUTER BENCHMARK (3 Tasks Sequential, 5 Seeds, Zero Replay) ===")
    for name, s in cl["summary"].items():
        print(
            f"  {name:26s} | Avg Acc: {s['avg_acc_mean']:5.2f}±{s['avg_acc_std']:4.2f}% | "
            f"Task-1 Retention: {s['task0_retention_mean']:5.2f}% | "
            f"Forgetting: {s['forgetting_mean']:5.2f}±{s['forgetting_std']:4.2f}%"
        )
    print(f"\nSaved JSON: {out_json}\nSaved PNG : {out_png}")


if __name__ == "__main__":
    main()
