"""HotpathDetector: identifies high-spend repetitive agent workflows ready for compilation."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List

from .config import HotpathConfig
from .store import TraceStore


@dataclass
class DetectedHotpath:
    workflow_id: str
    suggested_name: str
    system_prompt_preview: str
    total_calls: int
    distinct_outputs: int
    total_frontier_cost_usd: float
    projected_monthly_savings_usd: float
    avg_latency_ms: float
    compilable: bool
    reason: str
    compiled_skill_id: str | None = None
    compiled_status: str | None = None

    def to_dict(self) -> Dict:
        return asdict(self)


def _infer_friendly_name(system_prompt: str, workflow_id: str) -> str:
    p = (system_prompt or "").lower()
    if any(k in p for k in ("support", "ticket", "refund", "shopify", "order", "helpdesk")):
        return "Support Ticket Triage"
    if any(k in p for k in ("freight", "shipment", "bol", "carrier", "dispatch", "logistics", "invoice")):
        return "Freight Email Router"
    if any(k in p for k in ("dental", "clinic", "receptionist", "appointment", "caller", "voice", "hvac")):
        return "Voice Receptionist Router"
    if any(k in p for k in ("guardrail", "injection", "security", "policy", "moderate")):
        return "Policy Guardrail Gate"
    words = [w.strip(".,:;!?()[]{}\"'") for w in (system_prompt or "").split()[:5]]
    clean = " ".join(w for w in words if w).title()
    return clean if clean else f"Workflow {workflow_id}"


class HotpathDetector:
    """Analyzes recorded frontier traces to surface the highest-ROI compilation candidates."""

    def __init__(self, store: TraceStore, config: HotpathConfig):
        self.store = store
        self.config = config

    def detect(self, assumed_monthly_multiplier: float = 30.0) -> List[DetectedHotpath]:
        """Rank workflows by projected monthly cost savings and compilation readiness."""
        stats = self.store.get_workflow_stats()
        results: List[DetectedHotpath] = []

        for row in stats:
            wf_id = row["workflow_id"]
            total_calls = int(row["total_calls"])
            distinct_outputs = int(row["distinct_outputs"])
            frontier_cost = float(row["total_frontier_cost"] or 0.0)
            avg_ms = float(row["avg_latency_ms"] or 0.0)
            sys_prompt = row["system_prompt"] or ""

            existing = self.store.get_skill_by_workflow(wf_id)

            # Project ~82% cost reduction on offloaded traffic scaled to monthly volume
            projected_monthly = frontier_cost * assumed_monthly_multiplier * 0.82

            if total_calls < self.config.min_traces_to_detect:
                compilable = False
                reason = f"Need {self.config.min_traces_to_detect - total_calls} more traces"
            elif distinct_outputs < 2:
                compilable = False
                reason = "Only 1 distinct output observed so far"
            elif distinct_outputs > self.config.max_distinct_outputs:
                compilable = False
                reason = f"High output cardinality ({distinct_outputs}) — better suited for frontier"
            else:
                compilable = True
                reason = "Ready to compile into isolated specialist cartridge"

            results.append(
                DetectedHotpath(
                    workflow_id=wf_id,
                    suggested_name=existing.name if existing else _infer_friendly_name(sys_prompt, wf_id),
                    system_prompt_preview=(sys_prompt[:140] + "...") if len(sys_prompt) > 140 else sys_prompt,
                    total_calls=total_calls,
                    distinct_outputs=distinct_outputs,
                    total_frontier_cost_usd=round(frontier_cost, 6),
                    projected_monthly_savings_usd=round(projected_monthly, 2),
                    avg_latency_ms=round(avg_ms, 1),
                    compilable=compilable,
                    reason=reason,
                    compiled_skill_id=existing.skill_id if existing else None,
                    compiled_status=existing.status if existing else None,
                )
            )

        results.sort(key=lambda r: (r.compilable, r.projected_monthly_savings_usd), reverse=True)
        return results
