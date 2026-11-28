"""Real Pretrained Transformer PEFT LoRA Specialist Benchmark (CPU-reproducible).

Trains and verifies physically isolated PEFT LoRA adapters on top of a frozen pretrained
Transformer backbone (`distilgpt2`, 82M params) across:
  1. Freight Broker Email Router (strictly unseen eval templates)
  2. Banking77 Top-8 Real Human Customer Intents (`PolyAI/banking77`, zero synthetic text)

Saves verified metrics to `benchmarks/results/lora_benchmark.json`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hotpath.lora_backend import HFLoRASpecialist
from hotpath.workloads import generate_dataset


def _eval_lora(spec: HFLoRASpecialist, ev_x: List[str], ev_y: List[str], conf_thr: float = 0.70) -> Dict:
    correct = 0
    conf_n = 0
    conf_ok = 0
    lats = []
    for x, y in zip(ev_x, ev_y):
        t0 = time.perf_counter()
        pred, conf = spec.predict(x)
        lats.append((time.perf_counter() - t0) * 1000.0)
        ok = pred == y
        if ok:
            correct += 1
        if conf >= conf_thr:
            conf_n += 1
            if ok:
                conf_ok += 1
    return {
        "eval_samples": len(ev_x),
        "overall_accuracy_pct": round((correct / max(len(ev_x), 1)) * 100.0, 2),
        "confident_offload_pct": round((conf_n / max(len(ev_x), 1)) * 100.0, 2),
        "confident_parity_pct": round((conf_ok / max(conf_n, 1)) * 100.0, 2) if conf_n else 0.0,
        "cpu_p50_ms": round(float(np.percentile(lats, 50)), 2),
    }


def run_benchmark() -> Dict:
    base_model = "distilgpt2"
    results = {"base_model": base_model, "tasks": []}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # Task 1: Enterprise Freight Router (strictly unseen eval templates)
        print(f"[LoRA] Training isolated PEFT LoRA adapter on {base_model} for Freight Router...")
        tr_x, tr_y = generate_dataset("freight_router", n_per_class=16, seed=42, split="train")
        ev_x, ev_y = generate_dataset("freight_router", n_per_class=8, seed=99, split="eval")
        spec1 = HFLoRASpecialist(base_model_name=base_model, rank=8, alpha=16)
        m1 = spec1.train_and_save(tr_x, tr_y, adapter_dir=tmp / "lora_freight", epochs=6, lr=2e-3, batch_size=16)
        reloaded1 = HFLoRASpecialist.reload_offline_adapter(tmp / "lora_freight")
        ev1 = _eval_lora(reloaded1, ev_x, ev_y, conf_thr=0.70)
        results["tasks"].append(
            {
                "task": "Freight Broker Email Router (Unseen Eval Templates)",
                "classes": len(m1.labels),
                "train_samples": len(tr_x),
                "adapter_size_kb": m1.adapter_size_kb,
                "trainable_params": m1.trainable_params,
                "total_params": m1.total_params,
                "trainable_pct": m1.trainable_pct,
                "train_seconds": m1.train_seconds,
                **ev1,
            }
        )
        print("  Freight LoRA:", results["tasks"][-1])

        # Task 2: Real Human Banking77 Top-8 Intents (zero synthetic text)
        print(f"[LoRA] Training isolated PEFT LoRA adapter on {base_model} for Real Banking77 (8 intents)...")
        from datasets import load_dataset

        ds = load_dataset("PolyAI/banking77")
        label_names = ds["train"].features["label"].names
        counts = Counter(ds["train"]["label"])
        top8 = [lbl for lbl, _ in counts.most_common(8)]
        top8_set = set(top8)

        b_tr_x, b_tr_y = [], []
        per_cls_cap = Counter()
        for row in ds["train"]:
            lbl = row["label"]
            if lbl in top8_set and per_cls_cap[lbl] < 24:
                b_tr_x.append(row["text"])
                b_tr_y.append(label_names[lbl])
                per_cls_cap[lbl] += 1

        b_ev_x, b_ev_y = [], []
        ev_cap = Counter()
        for row in ds["test"]:
            lbl = row["label"]
            if lbl in top8_set and ev_cap[lbl] < 12:
                b_ev_x.append(row["text"])
                b_ev_y.append(label_names[lbl])
                ev_cap[lbl] += 1

        spec2 = HFLoRASpecialist(base_model_name=base_model, rank=8, alpha=16)
        m2 = spec2.train_and_save(b_tr_x, b_tr_y, adapter_dir=tmp / "lora_banking", epochs=6, lr=2e-3, batch_size=16)
        reloaded2 = HFLoRASpecialist.reload_offline_adapter(tmp / "lora_banking")
        ev2 = _eval_lora(reloaded2, b_ev_x, b_ev_y, conf_thr=0.70)
        results["tasks"].append(
            {
                "task": "Banking77 Top-8 Real Human Fintech Intents",
                "classes": len(m2.labels),
                "train_samples": len(b_tr_x),
                "adapter_size_kb": m2.adapter_size_kb,
                "trainable_params": m2.trainable_params,
                "total_params": m2.total_params,
                "trainable_pct": m2.trainable_pct,
                "train_seconds": m2.train_seconds,
                **ev2,
            }
        )
        print("  Banking77 LoRA:", results["tasks"][-1])

    out_path = ROOT / "benchmarks" / "results" / "lora_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verified PEFT LoRA benchmark to {out_path}")
    return results


if __name__ == "__main__":
    run_benchmark()
