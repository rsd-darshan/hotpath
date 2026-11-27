"""Fast, deterministic, zero-download text feature encoder for sub-millisecond CPU/GPU routing."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

import numpy as np
import torch


_WORD_RE = re.compile(r"[a-z0-9_]+")


class HashedNgramVectorizer:
    """Stateless signed-hashing word (1-2 gram) + char (3-4 gram) L2-normalized feature encoder.

    Produces a dense float32 tensor in <0.2ms on CPU with zero vocabulary drift across
    continual learning tasks (new words/slang/SKUs hash cleanly without resizing layers).
    """

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _hash_signed(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return idx, sign

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        clean = (text or "").lower().strip()
        words = _WORD_RE.findall(clean)

        # Unigrams (weight 1.5)
        for w in words:
            idx, sign = self._hash_signed(f"w:{w}")
            vec[idx] += 1.5 * sign

        # Bigrams (weight 1.25)
        for i in range(len(words) - 1):
            idx, sign = self._hash_signed(f"b:{words[i]}_{words[i + 1]}")
            vec[idx] += 1.25 * sign

        # Character 3-grams and 4-grams for typos, SKUs, order IDs, domain suffixes (weight 0.5)
        compact = f" {clean} "
        if len(compact) <= 400:
            for n in (3, 4):
                for i in range(0, max(0, len(compact) - n + 1), 2):
                    gram = compact[i : i + n]
                    idx, sign = self._hash_signed(f"c{n}:{gram}")
                    vec[idx] += 0.5 * sign

        # Sublinear TF scaling + L2 normalization
        nz = vec != 0.0
        if np.any(nz):
            vec[nz] = np.sign(vec[nz]) * (1.0 + np.log1p(np.abs(vec[nz])))
            norm = float(math.sqrt(float(np.dot(vec, vec))))
            if norm > 1e-8:
                vec /= norm
        return vec

    def encode_batch(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros((0, self.dim), dtype=torch.float32)
        arr = np.stack([self.encode_one(t) for t in texts], axis=0)
        return torch.from_numpy(arr)

    @staticmethod
    def batch_cosine(query: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
        """Cosine similarity between query (B, D) and centroids (K, D)."""
        q = torch.nn.functional.normalize(query, dim=-1)
        c = torch.nn.functional.normalize(centroids, dim=-1)
        return q @ c.T


def combine_prompt_and_input(system_prompt: str, user_input: str) -> str:
    """Compact combined representation for workflow-level routing."""
    sys_short = " ".join((system_prompt or "").split())[:220]
    return f"[SYS] {sys_short} [USR] {user_input}"
