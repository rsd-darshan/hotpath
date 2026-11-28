"""ContinualBouncer: Thread-safe continual router + confidence/OOD/high-risk-label safety gate.

Routes incoming agent requests to the right isolated CompiledSkill cartridge when confident,
or escalates immediately to the Frontier LLM when uncertain, out-of-distribution, or hitting
a high-risk `always_escalate` label. Protected by ClampedDecoupledFisher on the shared encoder.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from .compiler import CompiledSkill
from .config import HotpathConfig
from .features import HashedNgramVectorizer, combine_prompt_and_input
from .fisher import ClampedDecoupledFisher


class RouterNet(nn.Module):
    """Expandable discriminative router predicting which compiled skill handles an input."""

    def __init__(self, input_dim: int, hidden_dim: int = 96, num_skills: int = 1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, max(num_skills, 1))

    def expand_head(self, new_num_skills: int) -> None:
        old_out = self.head.out_features
        if new_num_skills <= old_out:
            return
        new_head = nn.Linear(self.head.in_features, new_num_skills)
        with torch.no_grad():
            new_head.weight[:old_out].copy_(self.head.weight)
            new_head.bias[:old_out].copy_(self.head.bias)
        self.head = new_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


@dataclass
class RouteDecision:
    action: str  # "serve_specialist" | "escalate_to_frontier" | "no_skill"
    skill_id: Optional[str]
    skill_name: Optional[str]
    output: Optional[str]
    router_confidence: float
    specialist_confidence: float
    normalized_entropy: float
    ood_cosine: float
    latency_ms: float
    reason: str
    top_predictions: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


class ContinualBouncer:
    """Maintains isolated compiled skills and a thread-safe Fisher-protected continual router."""

    def __init__(self, config: HotpathConfig):
        self.config = config
        self.vectorizer = HashedNgramVectorizer(dim=config.feature_dim)
        self.skills: Dict[str, CompiledSkill] = {}
        self.skill_order: List[str] = []
        self.workflow_to_skill: Dict[str, str] = {}
        self.router: Optional[RouterNet] = None
        self.fisher = ClampedDecoupledFisher(
            fisher_lambda=config.router_fisher_lambda,
            max_pull=config.router_fisher_max_pull,
        )
        self._skill_exemplars: Dict[int, torch.Tensor] = {}
        self._lock = threading.RLock()

    def register_skill(
        self,
        skill: CompiledSkill,
        system_prompt: str,
        sample_inputs: Sequence[str],
        epochs: int = 14,
        lr: float = 3e-3,
    ) -> None:
        """Register an isolated skill cartridge and continually update the router under lock."""
        with self._lock:
            self.skills[skill.skill_id] = skill
            self.workflow_to_skill[skill.workflow_id] = skill.skill_id

            if skill.skill_id in self.skill_order:
                skill_idx = self.skill_order.index(skill.skill_id)
            else:
                skill_idx = len(self.skill_order)
                self.skill_order.append(skill.skill_id)

            num_skills = len(self.skill_order)
            if self.router is None:
                self.router = RouterNet(
                    input_dim=self.config.feature_dim,
                    hidden_dim=96,
                    num_skills=num_skills,
                )
            else:
                self.router.expand_head(num_skills)

            raw_texts = list(sample_inputs) or [skill.name]
            combined_texts = [combine_prompt_and_input(system_prompt, s) for s in raw_texts]
            X_new = self.vectorizer.encode_batch(raw_texts + combined_texts)
            y_new = torch.full((X_new.shape[0],), skill_idx, dtype=torch.long)

            half = len(raw_texts)
            ex_raw = X_new[: min(20, half)]
            ex_comb = X_new[half : half + min(20, half)]
            self._skill_exemplars[skill_idx] = torch.cat([ex_raw, ex_comb], dim=0).detach().clone()

            if num_skills >= 2:
                neg_xs, neg_ys = [], []
                for prev_idx, prev_x in self._skill_exemplars.items():
                    if prev_idx != skill_idx:
                        neg_xs.append(prev_x)
                        neg_ys.append(torch.full((prev_x.shape[0],), prev_idx, dtype=torch.long))
                X_train = torch.cat([X_new] + neg_xs, dim=0) if neg_xs else X_new
                y_train = torch.cat([y_new] + neg_ys, dim=0) if neg_ys else y_new

                opt = torch.optim.AdamW(self.router.parameters(), lr=lr, weight_decay=1e-3)
                self.router.train()
                bs = min(32, X_train.shape[0])
                for _ in range(epochs):
                    perm = torch.randperm(X_train.shape[0])
                    for start in range(0, X_train.shape[0], bs):
                        idx = perm[start : start + bs]
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(self.router(X_train[idx]), y_train[idx])
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.router.parameters(), 2.0)
                        opt.step()
                        self.fisher.post_step(self.router, lr=lr)
                self.router.eval()

                self.fisher.consolidate(
                    self.router,
                    batches=[(X_train, y_train)],
                    param_prefix_filter=("encoder",),
                )

    @torch.no_grad()
    def route(
        self,
        system_prompt: str,
        user_input: str,
        workflow_id: Optional[str] = None,
        allowed_skill_ids: Optional[Set[str]] = None,
        skill_thresholds: Optional[Dict[str, Dict]] = None,
    ) -> RouteDecision:
        """Select the best candidate skill and decide whether to serve locally or escalate to Frontier.

        Safety invariants:
        - Masking paused/stale skills NEVER renormalizes probabilities to 1.0 (prevents hijacking).
        - Per-skill custom thresholds & always-escalate labels are enforced before serving.
        """
        t0 = time.perf_counter()
        with self._lock:
            if not self.skills:
                return RouteDecision(
                    action="no_skill",
                    skill_id=None,
                    skill_name=None,
                    output=None,
                    router_confidence=0.0,
                    specialist_confidence=0.0,
                    normalized_entropy=1.0,
                    ood_cosine=0.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    reason="No compiled skills registered yet",
                )

            if allowed_skill_ids is not None and len(allowed_skill_ids) == 0:
                return RouteDecision(
                    action="no_skill",
                    skill_id=None,
                    skill_name=None,
                    output=None,
                    router_confidence=0.0,
                    specialist_confidence=0.0,
                    normalized_entropy=1.0,
                    ood_cosine=0.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    reason="No live skills enabled",
                )

            router_conf = 1.0
            target_skill_id: Optional[str] = None

            if workflow_id and workflow_id in self.workflow_to_skill:
                cand = self.workflow_to_skill[workflow_id]
                if allowed_skill_ids is None or cand in allowed_skill_ids:
                    target_skill_id = cand

            if target_skill_id is None:
                if len(self.skill_order) == 1:
                    only_id = self.skill_order[0]
                    if allowed_skill_ids is None or only_id in allowed_skill_ids:
                        target_skill_id = only_id
                        # Single-skill fuzzy route: score via centroid affinity instead of hardcoded 1.0
                        sk = self.skills[only_id]
                        x_u = F.normalize(self.vectorizer.encode_batch([user_input]), dim=-1)
                        sim = max(
                            float((x_u @ sk.centroid.unsqueeze(-1)).item()),
                            float((x_u @ sk.class_centroids.T).max().item()),
                        )
                        router_conf = min(1.0, max(0.0, sim * 3.0))
                elif self.router is not None:
                    self.router.eval()
                    query_text = (
                        combine_prompt_and_input(system_prompt, user_input)
                        if system_prompt.strip()
                        else user_input
                    )
                    x_r = self.vectorizer.encode_batch([query_text])
                    probs = F.softmax(self.router(x_r), dim=-1).squeeze(0)

                    x_u = F.normalize(self.vectorizer.encode_batch([user_input]), dim=-1)
                    affinities = []
                    for sid in self.skill_order:
                        sk = self.skills[sid]
                        sim_g = float((x_u @ sk.centroid.unsqueeze(-1)).item())
                        sim_c = float((x_u @ sk.class_centroids.T).max().item())
                        affinities.append(max(sim_g, sim_c, 0.0))
                    aff_t = torch.tensor(affinities, dtype=torch.float32)
                    if aff_t.sum().item() > 1e-6:
                        aff_probs = F.softmax(aff_t * 10.0, dim=-1)
                        probs = 0.55 * probs + 0.45 * aff_probs

                    # Keep UNMASKED probabilities so pausing a skill never inflates confidence on another skill
                    if allowed_skill_ids is not None:
                        mask = torch.tensor(
                            [1.0 if sid in allowed_skill_ids else 0.0 for sid in self.skill_order],
                            dtype=torch.float32,
                        )
                        if mask.sum().item() == 0:
                            return RouteDecision(
                                action="no_skill",
                                skill_id=None,
                                skill_name=None,
                                output=None,
                                router_confidence=0.0,
                                specialist_confidence=0.0,
                                normalized_entropy=1.0,
                                ood_cosine=0.0,
                                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                                reason="No live skills enabled",
                            )
                        masked_probs = probs * mask
                        r_conf, r_idx = masked_probs.max(dim=0)
                    else:
                        r_conf, r_idx = probs.max(dim=0)

                    router_conf = float(r_conf.item())
                    target_skill_id = self.skill_order[int(r_idx.item())]

            if target_skill_id is None or target_skill_id not in self.skills:
                return RouteDecision(
                    action="no_skill",
                    skill_id=None,
                    skill_name=None,
                    output=None,
                    router_confidence=0.0,
                    specialist_confidence=0.0,
                    normalized_entropy=1.0,
                    ood_cosine=0.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    reason="No matching live skill",
                )

            skill = self.skills[target_skill_id]
            ov = (skill_thresholds or {}).get(target_skill_id, {})
            conf_thr = float(ov.get("confidence_threshold") or self.config.confidence_threshold)
            ood_thr = float(ov.get("min_ood_cosine") or self.config.min_ood_cosine)
            always_esc = set(ov.get("always_escalate_labels") or [])

            pred = skill.predict(
                user_input=user_input,
                confidence_threshold=conf_thr,
                max_normalized_entropy=self.config.max_normalized_entropy,
                min_ood_cosine=ood_thr,
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if router_conf < 0.70:
            return RouteDecision(
                action="escalate_to_frontier",
                skill_id=skill.skill_id,
                skill_name=skill.name,
                output=pred.output,
                router_confidence=round(router_conf, 4),
                specialist_confidence=pred.confidence,
                normalized_entropy=pred.normalized_entropy,
                ood_cosine=pred.ood_cosine,
                latency_ms=total_ms,
                reason=f"Ambiguous workflow routing (router_conf={router_conf:.2f} < 0.70)",
                top_predictions=pred.top_predictions,
            )

        if pred.output in always_esc:
            return RouteDecision(
                action="escalate_to_frontier",
                skill_id=skill.skill_id,
                skill_name=skill.name,
                output=pred.output,
                router_confidence=round(router_conf, 4),
                specialist_confidence=pred.confidence,
                normalized_entropy=pred.normalized_entropy,
                ood_cosine=pred.ood_cosine,
                latency_ms=total_ms,
                reason=f"High-risk label '{pred.output}' pinned to always-escalate to Frontier",
                top_predictions=pred.top_predictions,
            )

        if not pred.in_distribution:
            reasons = []
            if pred.confidence < conf_thr:
                reasons.append(f"conf={pred.confidence:.2f} < {conf_thr:.2f}")
            if pred.normalized_entropy > self.config.max_normalized_entropy:
                reasons.append(f"entropy={pred.normalized_entropy:.2f} > {self.config.max_normalized_entropy:.2f}")
            if pred.ood_cosine < ood_thr:
                reasons.append(f"ood_sim={pred.ood_cosine:.2f} < {ood_thr:.2f}")
            return RouteDecision(
                action="escalate_to_frontier",
                skill_id=skill.skill_id,
                skill_name=skill.name,
                output=pred.output,
                router_confidence=round(router_conf, 4),
                specialist_confidence=pred.confidence,
                normalized_entropy=pred.normalized_entropy,
                ood_cosine=pred.ood_cosine,
                latency_ms=total_ms,
                reason="Escalated safely to Frontier (" + ", ".join(reasons) + ")",
                top_predictions=pred.top_predictions,
            )

        return RouteDecision(
            action="serve_specialist",
            skill_id=skill.skill_id,
            skill_name=skill.name,
            output=pred.output,
            router_confidence=round(router_conf, 4),
            specialist_confidence=pred.confidence,
            normalized_entropy=pred.normalized_entropy,
            ood_cosine=pred.ood_cosine,
            latency_ms=total_ms,
            reason=f"Served by isolated {skill.name} cartridge (conf={pred.confidence:.2f}, thr={conf_thr:.2f})",
            top_predictions=pred.top_predictions,
        )
