"""ShadowEvaluator: zero-leakage shadow verification with confusion matrix, disagreements, and Pareto curve."""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Sequence

import numpy as np

from .compiler import CompiledSkill
from .config import HotpathConfig
from .store import TraceStore


@dataclass
class ShadowReport:
    skill_id: str
    skill_name: str
    samples_evaluated: int
    confident_samples: int
    escalated_samples: int
    agreement_on_confident: float
    overall_exact_agreement: float
    specialist_p50_ms: float
    specialist_p95_ms: float
    frontier_avg_ms: float
    speedup_x: float
    eligible_for_promotion: bool
    reason: str
    labels: List[str] = field(default_factory=list)
    confusion_matrix: List[List[int]] = field(default_factory=list)
    per_class_metrics: List[Dict[str, Any]] = field(default_factory=list)
    disagreements: List[Dict[str, Any]] = field(default_factory=list)
    threshold_curve: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ShadowEvaluator:
    """Enforces honest shadow verification before flipping any specialist live."""

    def __init__(self, config: HotpathConfig, store: TraceStore | None = None):
        self.config = config
        self.store = store

    def evaluate_batch(
        self,
        skill: CompiledSkill,
        inputs: Sequence[str],
        frontier_outputs: Sequence[str],
        frontier_avg_ms: float = 850.0,
        auto_promote: bool = False,
        confidence_threshold: float | None = None,
        min_ood_cosine: float | None = None,
    ) -> ShadowReport:
        assert len(inputs) == len(frontier_outputs)
        n = len(inputs)
        if n == 0:
            raise ValueError("Shadow evaluation requires at least 1 sample")

        conf_thr = float(confidence_threshold or self.config.confidence_threshold)
        ood_thr = float(min_ood_cosine or self.config.min_ood_cosine)

        exact_matches = 0
        confident_count = 0
        confident_matches = 0
        spec_latencies: List[float] = []

        # Collect labels & per-row diagnostics
        label_set = sorted(set(skill.labels) | {str(o).strip() for o in frontier_outputs})
        lbl_to_idx = {lbl: i for i, lbl in enumerate(label_set)}
        cm = [[0 for _ in label_set] for _ in label_set]
        per_cls_total = {lbl: 0 for lbl in label_set}
        per_cls_conf = {lbl: 0 for lbl in label_set}
        per_cls_tp = {lbl: 0 for lbl in label_set}
        per_cls_pred = {lbl: 0 for lbl in label_set}

        disagreements: List[Dict[str, Any]] = []
        raw_rows: List[tuple[float, float, float, bool]] = []  # (conf, entropy, ood, agreed)

        for x, f_out in zip(inputs, frontier_outputs):
            pred = skill.predict(
                user_input=x,
                confidence_threshold=conf_thr,
                max_normalized_entropy=self.config.max_normalized_entropy,
                min_ood_cosine=ood_thr,
            )
            spec_latencies.append(pred.latency_ms)
            f_clean = str(f_out).strip()
            p_clean = pred.output.strip()
            agreed = p_clean.lower() == f_clean.lower()
            raw_rows.append((pred.confidence, pred.normalized_entropy, pred.ood_cosine, agreed))

            if f_clean in lbl_to_idx and p_clean in lbl_to_idx:
                cm[lbl_to_idx[f_clean]][lbl_to_idx[p_clean]] += 1
            if f_clean in per_cls_total:
                per_cls_total[f_clean] += 1
            if p_clean in per_cls_pred:
                per_cls_pred[p_clean] += 1

            if agreed:
                exact_matches += 1
                if f_clean in per_cls_tp:
                    per_cls_tp[f_clean] += 1
            elif len(disagreements) < 15:
                disagreements.append(
                    {
                        "input": x[:220],
                        "frontier_output": f_clean,
                        "specialist_output": p_clean,
                        "confidence": pred.confidence,
                        "ood_cosine": pred.ood_cosine,
                        "escalated": not pred.in_distribution,
                    }
                )

            if pred.in_distribution:
                confident_count += 1
                if f_clean in per_cls_conf:
                    per_cls_conf[f_clean] += 1
                if agreed:
                    confident_matches += 1

            if self.store is not None:
                # Honest accounting: OOD escalations NEVER inflate shadow_agreement!
                self.store.record_shadow_observation(
                    skill_id=skill.skill_id,
                    agreed=agreed,
                    specialist_ms=pred.latency_ms,
                    frontier_ms=frontier_avg_ms,
                    confident=pred.in_distribution,
                )

        per_class_metrics = []
        for lbl in label_set:
            sup = per_cls_total[lbl]
            if sup == 0:
                continue
            tp = per_cls_tp[lbl]
            pred_n = per_cls_pred[lbl]
            rec = tp / sup if sup else 0.0
            prec = tp / pred_n if pred_n else 0.0
            off = per_cls_conf[lbl] / sup if sup else 0.0
            per_class_metrics.append(
                {
                    "label": lbl,
                    "support": sup,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "offload_rate": round(off, 4),
                }
            )

        # Pareto curve across thresholds (0.50 -> 0.98) for instant browser slider updates
        threshold_curve = []
        for thr in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.98]:
            c_rows = [
                r for r in raw_rows
                if r[0] >= thr and r[1] <= self.config.max_normalized_entropy and r[2] >= ood_thr
            ]
            c_n = len(c_rows)
            c_ok = sum(1 for r in c_rows if r[3])
            offload_r = c_n / n
            parity_r = (c_ok / c_n) if c_n > 0 else 1.0
            threshold_curve.append(
                {
                    "threshold": thr,
                    "offload_pct": round(offload_r * 100.0, 2),
                    "confident_parity_pct": round(parity_r * 100.0, 2),
                    "confident_samples": c_n,
                    "escalated_samples": n - c_n,
                }
            )

        overall_acc = exact_matches / n
        conf_acc = (confident_matches / confident_count) if confident_count > 0 else 0.0
        p50 = float(np.percentile(spec_latencies, 50))
        p95 = float(np.percentile(spec_latencies, 95))
        speedup = frontier_avg_ms / max(p50, 0.05)

        eligible = (
            n >= self.config.shadow_min_samples
            and conf_acc >= self.config.shadow_min_agreement
            and confident_count >= max(5, int(n * 0.5))
        )
        if eligible:
            reason = f"PASSED gate ({conf_acc * 100:.1f}% agreement on {confident_count}/{n} confident holdout calls)"
            if auto_promote and self.store is not None:
                self.store.update_skill_status(skill.skill_id, "live")
        else:
            reason = (
                f"HELD in shadow (agreement={conf_acc * 100:.1f}%, "
                f"confident={confident_count}/{n}, target>={self.config.shadow_min_agreement * 100:.0f}%)"
            )

        return ShadowReport(
            skill_id=skill.skill_id,
            skill_name=skill.name,
            samples_evaluated=n,
            confident_samples=confident_count,
            escalated_samples=n - confident_count,
            agreement_on_confident=round(conf_acc, 4),
            overall_exact_agreement=round(overall_acc, 4),
            specialist_p50_ms=round(p50, 3),
            specialist_p95_ms=round(p95, 3),
            frontier_avg_ms=round(frontier_avg_ms, 1),
            speedup_x=round(speedup, 1),
            eligible_for_promotion=eligible,
            reason=reason,
            labels=label_set,
            confusion_matrix=cm,
            per_class_metrics=per_class_metrics,
            disagreements=disagreements,
            threshold_curve=threshold_curve,
        )
