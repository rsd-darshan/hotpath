"""ShadowEvaluator: silently compares compiled skills against Frontier before live promotion."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Sequence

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

    def to_dict(self) -> Dict:
        return asdict(self)


class ShadowEvaluator:
    """Enforces the zero-risk shadow verification gate before flipping any specialist live."""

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
    ) -> ShadowReport:
        assert len(inputs) == len(frontier_outputs)
        n = len(inputs)
        if n == 0:
            raise ValueError("Shadow evaluation requires at least 1 sample")

        exact_matches = 0
        confident_count = 0
        confident_matches = 0
        spec_latencies = []

        for x, f_out in zip(inputs, frontier_outputs):
            pred = skill.predict(
                user_input=x,
                confidence_threshold=self.config.confidence_threshold,
                max_normalized_entropy=self.config.max_normalized_entropy,
                min_ood_cosine=self.config.min_ood_cosine,
            )
            spec_latencies.append(pred.latency_ms)
            agreed = pred.output.strip().lower() == f_out.strip().lower()
            if agreed:
                exact_matches += 1
            if pred.in_distribution:
                confident_count += 1
                if agreed:
                    confident_matches += 1
            if self.store is not None:
                self.store.record_shadow_observation(
                    skill_id=skill.skill_id,
                    agreed=agreed if pred.in_distribution else True,
                    specialist_ms=pred.latency_ms,
                    frontier_ms=frontier_avg_ms,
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
            reason = f"PASSED gate ({conf_acc * 100:.1f}% agreement on {confident_count}/{n} confident calls)"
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
        )
