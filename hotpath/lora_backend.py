"""Real HuggingFace + PEFT LoRA specialist backend for GPU/cloud scaling.

Compiles physically isolated LoRA adapter weights (`adapter_model.safetensors` / `.bin`)
on top of any frozen HuggingFace sequence-classification backbone (`Qwen2.5-1.5B`,
`Llama-3.2-3B`, `distilbert-base-uncased`, or a tiny offline test backbone for CI).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification


@dataclass
class LoRACompileMetrics:
    adapter_dir: str
    adapter_size_kb: float
    trainable_params: int
    total_params: int
    trainable_pct: float
    train_loss: float
    train_seconds: float
    labels: List[str]


class SimpleOfflineTokenizer:
    """Zero-download hash tokenizer used strictly for offline unit-test verification of PEFT LoRA."""

    def __init__(self, vocab_size: int = 512, max_length: int = 48):
        self.vocab_size = vocab_size
        self.max_length = max_length

    def __call__(self, texts: Sequence[str], padding: bool = True, truncation: bool = True, return_tensors: str = "pt"):
        rows = []
        masks = []
        for t in texts:
            toks = [2 + (abs(hash(w)) % (self.vocab_size - 4)) for w in (t or "").lower().split()[: self.max_length]]
            if not toks:
                toks = [1]
            rows.append(toks)
            masks.append([1] * len(toks))
        max_len = max(len(r) for r in rows)
        padded = [r + [0] * (max_len - len(r)) for r in rows]
        pad_mask = [m + [0] * (max_len - len(m)) for m in masks]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(pad_mask, dtype=torch.long),
        }


class HFLoRASpecialist:
    """Trains, saves, reloads, and serves physically isolated PEFT LoRA specialist adapters."""

    def __init__(
        self,
        base_model_name: Optional[str] = None,
        rank: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
        device: Optional[str] = None,
    ):
        self.base_model_name = base_model_name
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: Optional[nn.Module] = None
        self.tokenizer = None
        self.labels: List[str] = []

    def _build_base(self, num_labels: int) -> Tuple[nn.Module, object, List[str]]:
        if self.base_model_name:
            tok = AutoTokenizer.from_pretrained(self.base_model_name)
            if tok.pad_token is None and hasattr(tok, "eos_token") and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            base = AutoModelForSequenceClassification.from_pretrained(
                self.base_model_name, num_labels=num_labels
            )
            if base.config.pad_token_id is None and tok.pad_token_id is not None:
                base.config.pad_token_id = tok.pad_token_id
            targets = ["q_proj", "v_proj", "query", "value", "c_attn"]
            # Pick target module names actually present in this backbone
            present = {n.split(".")[-1] for n, _ in base.named_modules()}
            chosen = [t for t in targets if t in present] or ["query", "value"]
            return base, tok, chosen

        # Tiny offline BERT backbone for zero-download verification & CI testing
        cfg = BertConfig(
            vocab_size=512,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            num_labels=num_labels,
        )
        base = BertForSequenceClassification(cfg)
        return base, SimpleOfflineTokenizer(vocab_size=512), ["query", "value"]

    def train_and_save(
        self,
        inputs: Sequence[str],
        outputs: Sequence[str],
        adapter_dir: Path | str,
        epochs: int = 6,
        lr: float = 3e-3,
        batch_size: int = 16,
        seed: int = 42,
    ) -> LoRACompileMetrics:
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        self.labels = sorted(set(outputs))
        l2i = {l: i for i, l in enumerate(self.labels)}
        y_all = torch.tensor([l2i[o] for o in outputs], dtype=torch.long)

        base, tok, targets = self._build_base(num_labels=len(self.labels))
        self.tokenizer = tok

        lora_cfg = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            bias="none",
            task_type=TaskType.SEQ_CLS,
            target_modules=targets,
        )
        peft_model = get_peft_model(base, lora_cfg).to(self.device)
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in peft_model.parameters())

        enc = tok(list(inputs), padding=True, truncation=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        y_all = y_all.to(self.device)

        opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr)
        peft_model.train()
        last_loss = 0.0
        n = input_ids.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                out = peft_model(input_ids=input_ids[idx], attention_mask=attn_mask[idx], labels=y_all[idx])
                loss = out.loss
                loss.backward()
                opt.step()
                last_loss = float(loss.item())

        peft_model.eval()
        self.model = peft_model

        out_dir = Path(adapter_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(out_dir))
        (out_dir / "hotpath_meta.json").write_text(
            json.dumps({"labels": self.labels, "base_model": self.base_model_name or "offline_tiny_bert"})
        )

        size_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
        return LoRACompileMetrics(
            adapter_dir=str(out_dir),
            adapter_size_kb=round(size_bytes / 1024.0, 1),
            trainable_params=trainable,
            total_params=total,
            trainable_pct=round((trainable / max(total, 1)) * 100.0, 2),
            train_loss=round(last_loss, 4),
            train_seconds=round(time.perf_counter() - t0, 2),
            labels=self.labels,
        )

    @torch.no_grad()
    def predict(self, text: str) -> Tuple[str, float]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("LoRA model not trained or loaded")
        enc = self.tokenizer([text], padding=True, truncation=True, return_tensors="pt")
        logits = self.model(
            input_ids=enc["input_ids"].to(self.device),
            attention_mask=enc["attention_mask"].to(self.device),
        ).logits
        probs = F.softmax(logits, dim=-1).squeeze(0)
        conf, idx = probs.max(dim=0)
        return self.labels[int(idx.item())], round(float(conf.item()), 4)

    @classmethod
    def reload_offline_adapter(cls, adapter_dir: Path | str) -> "HFLoRASpecialist":
        """Reload a saved PEFT adapter on top of its frozen base architecture."""
        d = Path(adapter_dir)
        meta = json.loads((d / "hotpath_meta.json").read_text())
        labels = meta["labels"]
        inst = cls(base_model_name=None if meta["base_model"] == "offline_tiny_bert" else meta["base_model"])
        base, tok, _ = inst._build_base(num_labels=len(labels))
        inst.model = PeftModel.from_pretrained(base, str(d)).to(inst.device).eval()
        inst.tokenizer = tok
        inst.labels = labels
        return inst
