"""Clamped Decoupled Post-Step Fisher Continual Regularizer.

Why decoupled post-step instead of standard coupled EWC loss?
When optimizing with AdamW, adding `(lam / 2) * F * (theta - theta*)^2` directly into
the loss gets neutralized by AdamW's adaptive second-moment normalization (v_t).
Applying the Fisher pullback *after* `optimizer.step()`, stability-clamped via
`alpha = (lr * lam * F).clamp(max=max_pull)`, preserves prior-task decision boundaries
cleanly under AdamW without gradient explosion.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClampedDecoupledFisher:
    """Tracks diagonal Fisher importance and applies stability-clamped post-step consolidation."""

    def __init__(self, fisher_lambda: float = 40.0, max_pull: float = 0.85):
        self.fisher_lambda = fisher_lambda
        self.max_pull = max_pull
        self._anchors: List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = []

    @property
    def num_consolidated_tasks(self) -> int:
        return len(self._anchors)

    def consolidate(
        self,
        model: nn.Module,
        batches: Iterable[Tuple[torch.Tensor, torch.Tensor]],
        param_prefix_filter: Tuple[str, ...] = ("encoder",),
    ) -> int:
        """Estimate normalized diagonal Fisher over protected parameters and store anchor snapshot."""
        was_training = model.training
        model.eval()

        protected = {
            name: p
            for name, p in model.named_parameters()
            if p.requires_grad and (not param_prefix_filter or name.startswith(param_prefix_filter))
        }
        fisher: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p.data) for name, p in protected.items()
        }

        n_samples = 0
        for x, y in batches:
            model.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            bs = int(x.shape[0])
            n_samples += bs
            for name, p in protected.items():
                if p.grad is not None:
                    fisher[name] += (p.grad.detach() ** 2) * bs

        if n_samples > 0:
            # Normalize per-parameter Fisher so lambda behaves consistently across layers
            for name in fisher:
                f = fisher[name] / float(n_samples)
                mean_f = float(f.mean().item())
                if mean_f > 1e-12:
                    f = f / mean_f
                fisher[name] = f

        snapshot = {name: p.detach().clone() for name, p in protected.items()}
        self._anchors.append((snapshot, fisher))

        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
        return len(self._anchors)

    @torch.no_grad()
    def post_step(self, model: nn.Module, lr: float) -> float:
        """Apply clamped decoupled Fisher pullback directly after `optimizer.step()`.

        Update per parameter:
            theta <- theta - clamp(lr * lambda * sum_k F_k, max=max_pull) * (theta - theta_target)
        where theta_target is the Fisher-weighted consensus anchor across consolidated tasks.
        """
        if not self._anchors:
            return 0.0

        param_map = dict(model.named_parameters())
        total_shift = 0.0

        for name, p in param_map.items():
            # Check if this parameter is protected in any anchor
            weighted_target = None
            total_fisher = None
            for snapshot, fisher in self._anchors:
                if name not in snapshot:
                    continue
                f = fisher[name].to(p.device)
                s = snapshot[name].to(p.device)
                if weighted_target is None:
                    weighted_target = f * s
                    total_fisher = f.clone()
                else:
                    weighted_target = weighted_target + f * s
                    total_fisher = total_fisher + f

            if total_fisher is None or weighted_target is None:
                continue

            mask = total_fisher > 1e-12
            if not mask.any():
                continue

            consensus = torch.where(mask, weighted_target / total_fisher.clamp(min=1e-12), p.data)
            alpha = (lr * self.fisher_lambda * total_fisher).clamp(max=self.max_pull)
            delta = alpha * (p.data - consensus)
            p.data.sub_(delta)
            total_shift += float(delta.abs().mean().item())

        return total_shift

    def state_dict(self) -> Dict:
        return {
            "fisher_lambda": self.fisher_lambda,
            "max_pull": self.max_pull,
            "anchors": [
                (
                    {k: v.cpu() for k, v in snap.items()},
                    {k: v.cpu() for k, v in fish.items()},
                )
                for snap, fish in self._anchors
            ],
        }

    def load_state_dict(self, state: Dict) -> None:
        self.fisher_lambda = float(state["fisher_lambda"])
        self.max_pull = float(state["max_pull"])
        self._anchors = state["anchors"]
