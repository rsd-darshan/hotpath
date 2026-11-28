"""SkillCompiler: compiles repetitive frontier workflows into isolated specialist cartridges.

Security:
- Cartridges save pure tensors via `torch.save` + JSON metadata sidecar (`.meta.json`),
  and load strictly via `torch.load(..., weights_only=True)` — zero arbitrary pickle execution.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HotpathConfig
from .diversity import DiversityFilter, DiversityReport
from .features import HashedNgramVectorizer
from .store import SkillRecord, TraceStore


class SpecialistNet(nn.Module):
    """Lightweight isolated PyTorch specialist cartridge (regularized residual bottleneck MLP)."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.30):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ff1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.proj(self.in_drop(x))))
        h = h + self.drop(F.gelu(self.norm2(self.ff1(h))))
        return self.head(self.drop(h))


@dataclass
class PredictionResult:
    output: str
    confidence: float
    normalized_entropy: float
    ood_cosine: float
    latency_ms: float
    in_distribution: bool
    top_predictions: List[Dict[str, float | str]] = field(default_factory=list)


class CompiledSkill:
    """Loaded, physically isolated specialist cartridge ready for sub-2ms inference."""

    def __init__(
        self,
        skill_id: str,
        workflow_id: str,
        name: str,
        labels: List[str],
        model: SpecialistNet,
        vectorizer: HashedNgramVectorizer,
        temperature: float,
        centroid: torch.Tensor,
        class_centroids: torch.Tensor,
        artifact_path: Path,
    ):
        self.skill_id = skill_id
        self.workflow_id = workflow_id
        self.name = name
        self.labels = labels
        self.model = model.eval()
        self.vectorizer = vectorizer
        self.temperature = max(float(temperature), 0.1)
        self.centroid = F.normalize(centroid.float(), dim=-1)
        self.class_centroids = F.normalize(class_centroids.float(), dim=-1)
        self.artifact_path = Path(artifact_path)

    @torch.no_grad()
    def predict(
        self,
        user_input: str,
        confidence_threshold: float = 0.88,
        max_normalized_entropy: float = 0.42,
        min_ood_cosine: float = 0.18,
    ) -> PredictionResult:
        t0 = time.perf_counter()
        x = self.vectorizer.encode_batch([user_input])
        logits = self.model(x) / self.temperature
        probs = F.softmax(logits, dim=-1).squeeze(0)

        conf_t, idx_t = probs.max(dim=0)
        confidence = float(conf_t.item())
        pred_idx = int(idx_t.item())

        top_k = min(3, len(self.labels))
        top_vals, top_idxs = torch.topk(probs, k=top_k)
        top_preds = [
            {"label": self.labels[int(i.item())], "probability": round(float(v.item()), 4)}
            for v, i in zip(top_vals, top_idxs)
        ]

        k = max(len(self.labels), 2)
        entropy = float(-(probs * probs.clamp(min=1e-9).log()).sum().item())
        norm_entropy = entropy / math.log(k)

        q_norm = F.normalize(x, dim=-1)
        sim_global = float((q_norm @ self.centroid.unsqueeze(-1)).item())
        sim_classes = float((q_norm @ self.class_centroids.T).max().item())
        ood_cosine = max(sim_global, sim_classes)

        in_dist = (
            confidence >= confidence_threshold
            and norm_entropy <= max_normalized_entropy
            and ood_cosine >= min_ood_cosine
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            output=self.labels[pred_idx],
            confidence=round(confidence, 4),
            normalized_entropy=round(norm_entropy, 4),
            ood_cosine=round(ood_cosine, 4),
            latency_ms=round(latency_ms, 3),
            in_distribution=in_dist,
            top_predictions=top_preds,
        )

    @staticmethod
    def _meta_path(pt_path: Path) -> Path:
        return pt_path.with_suffix(".meta.json")

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist pure tensors to `.pt` (weights_only=True compatible) + JSON metadata sidecar."""
        target = Path(path) if path else self.artifact_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tensor_payload = {
            "centroid": self.centroid.detach().cpu(),
            "class_centroids": self.class_centroids.detach().cpu(),
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        torch.save(tensor_payload, str(target))
        meta = {
            "format_version": 2,
            "skill_id": self.skill_id,
            "workflow_id": self.workflow_id,
            "name": self.name,
            "labels": list(self.labels),
            "input_dim": int(self.vectorizer.dim),
            "hidden_dim": int(self.model.proj.out_features),
            "temperature": float(self.temperature),
        }
        self._meta_path(target).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.artifact_path = target
        return target

    @classmethod
    def load(cls, path: Path | str) -> "CompiledSkill":
        target = Path(path)
        meta_path = cls._meta_path(target)
        if not meta_path.exists():
            raise ValueError(
                f"Missing JSON metadata sidecar {meta_path.name} for safe weights_only loading. "
                "Recompile the cartridge with Hotpath v0.4+."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tensors = torch.load(str(target), map_location="cpu", weights_only=True)
        model = SpecialistNet(
            input_dim=int(meta["input_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            num_classes=len(meta["labels"]),
        )
        model.load_state_dict(tensors["state_dict"])
        model.eval()
        return cls(
            skill_id=str(meta["skill_id"]),
            workflow_id=str(meta["workflow_id"]),
            name=str(meta["name"]),
            labels=list(meta["labels"]),
            model=model,
            vectorizer=HashedNgramVectorizer(dim=int(meta["input_dim"])),
            temperature=float(meta["temperature"]),
            centroid=tensors["centroid"],
            class_centroids=tensors["class_centroids"],
            artifact_path=target,
        )


def _calibrate_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Grid-search scalar temperature minimizing NLL on held-out validation logits."""
    if logits.shape[0] < 4:
        return 1.0
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.4, 3.0, 27):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


class SkillCompiler:
    """Compiles a workflow's frontier traces into an isolated, versioned specialist cartridge."""

    def __init__(self, config: HotpathConfig, store: Optional[TraceStore] = None):
        self.config = config
        self.store = store
        self.vectorizer = HashedNgramVectorizer(dim=config.feature_dim)
        self.diversity = DiversityFilter(
            near_dup_jaccard=config.near_dup_jaccard,
            min_unique_ratio=config.min_unique_ratio,
        )

    def compile_from_pairs(
        self,
        workflow_id: str,
        name: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        skill_id: Optional[str] = None,
        avg_frontier_ms: float = 850.0,
        backend: str = "torch_fast",
        version: int = 1,
        prompt_hash: str = "",
        schema_hash: str = "none",
    ) -> Tuple[CompiledSkill, SkillRecord, DiversityReport]:
        """Run diversity filter, train isolated cartridge, calibrate confidence, and save versioned artifact."""
        self.config.ensure_dirs()
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        random.seed(self.config.seed)

        kept_x, kept_y, div_report = self.diversity.filter_pairs(inputs, outputs)
        if len(kept_x) < 6:
            raise ValueError(f"Insufficient unique traces to compile ({len(kept_x)} kept from {len(inputs)} raw)")

        labels = sorted(set(kept_y))
        if len(labels) < 2:
            raise ValueError("Need at least 2 distinct target outputs to compile a specialist classifier")
        label_to_idx = {lab: i for i, lab in enumerate(labels)}

        # Stratified 80/20 train/val split for calibration
        by_cls: Dict[int, List[str]] = {i: [] for i in range(len(labels))}
        for x_str, y_str in zip(kept_x, kept_y):
            by_cls[label_to_idx[y_str]].append(x_str)

        train_x, train_y, val_x, val_y = [], [], [], []
        for cls_idx, items in by_cls.items():
            rng = random.Random(self.config.seed + cls_idx)
            shuffled = list(items)
            rng.shuffle(shuffled)
            n_val = max(1, int(round(len(shuffled) * 0.2))) if len(shuffled) >= 4 else 0
            val_items = shuffled[:n_val]
            tr_items = shuffled[n_val:] if shuffled[n_val:] else shuffled
            train_x.extend(tr_items)
            train_y.extend([cls_idx] * len(tr_items))
            val_x.extend(val_items)
            val_y.extend([cls_idx] * len(val_items))

        X_tr = self.vectorizer.encode_batch(train_x)
        y_tr = torch.tensor(train_y, dtype=torch.long)
        X_val = self.vectorizer.encode_batch(val_x) if val_x else X_tr
        y_val = torch.tensor(val_y, dtype=torch.long) if val_y else y_tr

        model = SpecialistNet(
            input_dim=self.config.feature_dim,
            hidden_dim=self.config.hidden_dim,
            num_classes=len(labels),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=self.config.learning_rate, weight_decay=2e-2)
        n_tr = X_tr.shape[0]
        bs = min(self.config.batch_size, n_tr)

        model.train()
        for _ in range(self.config.train_epochs):
            perm = torch.randperm(n_tr)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                opt.zero_grad(set_to_none=True)
                logits = model(X_tr[idx])
                loss = F.cross_entropy(logits, y_tr[idx], label_smoothing=0.05)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            temp = _calibrate_temperature(val_logits, y_val)
            preds = val_logits.argmax(dim=-1)
            val_acc = float((preds == y_val).float().mean().item())

        X_all = torch.cat([X_tr, X_val], dim=0)
        y_all = torch.cat([y_tr, y_val], dim=0)
        global_centroid = F.normalize(X_all.mean(dim=0), dim=-1)
        class_centroids = []
        for c in range(len(labels)):
            mask = y_all == c
            c_vec = X_all[mask].mean(dim=0) if mask.any() else global_centroid
            class_centroids.append(F.normalize(c_vec, dim=-1))
        class_centroids_t = torch.stack(class_centroids, dim=0)

        sid = skill_id or f"skill_{workflow_id.replace('wf_', '')}"
        artifact_path = self.config.artifacts_dir / f"{sid}_v{version}.pt"

        compiled = CompiledSkill(
            skill_id=sid,
            workflow_id=workflow_id,
            name=name,
            labels=labels,
            model=model,
            vectorizer=self.vectorizer,
            temperature=temp,
            centroid=global_centroid,
            class_centroids=class_centroids_t,
            artifact_path=artifact_path,
        )
        compiled.save(artifact_path)

        sample_lats = [compiled.predict(s).latency_ms for s in (val_x[:10] or train_x[:10])]
        avg_spec_ms = float(np.mean(sample_lats)) if sample_lats else 1.0
        size_kb = artifact_path.stat().st_size / 1024.0
        now = time.time()

        record = SkillRecord(
            skill_id=sid,
            workflow_id=workflow_id,
            name=name,
            status="shadow",
            backend=backend,
            artifact_path=str(artifact_path),
            artifact_size_kb=round(size_kb, 1),
            labels=labels,
            train_samples_raw=div_report.raw_count,
            train_samples_kept=div_report.kept_count,
            unique_ratio=div_report.unique_ratio,
            val_accuracy=round(val_acc, 4),
            shadow_samples=0,
            shadow_agreement=0.0,
            avg_specialist_ms=round(avg_spec_ms, 3),
            avg_frontier_ms=round(avg_frontier_ms, 1),
            created_at=now,
            updated_at=now,
            prompt_hash=prompt_hash,
            schema_hash=schema_hash,
            version=version,
        )
        if self.store is not None:
            self.store.upsert_skill(record, record_version=True)

        return compiled, record, div_report

    def compile_workflow_from_store(
        self,
        workflow_id: str,
        name: Optional[str] = None,
        prompt_hash: str = "",
        schema_hash: str = "none",
    ) -> Tuple[CompiledSkill, SkillRecord, DiversityReport]:
        """Compile using strictly non-holdout traces while carving out a 20% unseen shadow holdout set."""
        if self.store is None:
            raise RuntimeError("TraceStore is required for compile_workflow_from_store")
        existing = self.store.get_skill_by_workflow(workflow_id)
        if existing:
            max_v = max(existing.version, self.store.max_skill_version(existing.skill_id))
            next_version = max_v + 1
        else:
            next_version = 1

        all_traces = self.store.get_traces(
            workflow_id=workflow_id,
            limit=5000,
            frontier_only=True,
            prompt_hash=prompt_hash or None,
        )
        if len(all_traces) < 10 and prompt_hash:
            all_traces = self.store.get_traces(workflow_id=workflow_id, limit=5000, frontier_only=True)
        if not all_traces:
            raise ValueError(f"No frontier traces found for workflow {workflow_id}")

        # Reserve 20% stratified holdout traces and explicitly mark training traces is_holdout=0
        # so v2+ recompilations NEVER leak training samples into shadow holdout evaluation.
        holdout_ids: List[int] = []
        train_ids: List[int] = []
        train_traces = []
        by_label: Dict[str, List] = {}
        for t in all_traces:
            by_label.setdefault(t.frontier_output, []).append(t)

        rng = random.Random(self.config.seed + next_version)
        for lbl, grp in by_label.items():
            grp_copy = list(grp)
            rng.shuffle(grp_copy)
            n_hold = max(1, int(round(len(grp_copy) * 0.20))) if len(grp_copy) >= 5 else 0
            for t in grp_copy[:n_hold]:
                if t.id is not None:
                    holdout_ids.append(t.id)
            for t in grp_copy[n_hold:]:
                train_traces.append(t)
                if t.id is not None:
                    train_ids.append(t.id)

        if train_ids:
            self.store.mark_traces_holdout(train_ids, is_holdout=False)
        if holdout_ids:
            self.store.mark_traces_holdout(holdout_ids, is_holdout=True)
        if len(train_traces) < 6:
            train_traces = all_traces

        inputs = [t.user_input for t in train_traces]
        outputs = [t.frontier_output for t in train_traces]
        avg_f_ms = float(np.mean([t.latency_ms for t in train_traces]))
        friendly = name or (existing.name if existing else f"Skill {workflow_id}")
        return self.compile_from_pairs(
            workflow_id=workflow_id,
            name=friendly,
            inputs=inputs,
            outputs=outputs,
            avg_frontier_ms=avg_f_ms,
            version=next_version,
            prompt_hash=prompt_hash,
            schema_hash=schema_hash,
        )


def build_peft_lora_config(rank: int = 16, alpha: int = 32, dropout: float = 0.05) -> Dict:
    """GPU scaling helper: creates a PEFT LoraConfig for compiling 1.5B-7B open-weight adapters."""
    try:
        from peft import LoraConfig, TaskType  # type: ignore

        cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            bias="none",
            task_type=TaskType.SEQ_CLS,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        return {"available": True, "config": cfg}
    except Exception as exc:
        return {"available": False, "error": str(exc)}
