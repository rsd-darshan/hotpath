"""Anti-collapse diversity filtering for skewed production agent traces.

Production traffic is heavily skewed (e.g., 90% identical retry/happy-path inputs).
Training directly on raw logs causes specialist mini-brains to collapse onto majority
patterns and ignore rare, high-stakes edge cases. This module enforces exact + near-duplicate
deduplication, computes `unique_ratio`, and balances class coverage before compilation.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Set, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.lower()))


def _shingles(text: str, k: int = 3) -> Set[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if len(toks) < k:
        return set(toks) if toks else {""}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


@dataclass
class DiversityReport:
    raw_count: int
    kept_count: int
    exact_dups_removed: int
    near_dups_removed: int
    unique_ratio: float
    class_counts_raw: Dict[str, int]
    class_counts_kept: Dict[str, int]
    passed_gate: bool

    def to_dict(self) -> Dict:
        return asdict(self)


class DiversityFilter:
    """Filters duplicate / near-duplicate traces and prevents majority-class collapse."""

    def __init__(
        self,
        near_dup_jaccard: float = 0.88,
        min_unique_ratio: float = 0.35,
        max_per_class_ratio: float = 3.5,
    ):
        self.near_dup_jaccard = near_dup_jaccard
        self.min_unique_ratio = min_unique_ratio
        self.max_per_class_ratio = max_per_class_ratio

    def filter_pairs(
        self,
        inputs: Sequence[str],
        outputs: Sequence[str],
    ) -> Tuple[List[str], List[str], DiversityReport]:
        """Deduplicate (input, output) pairs and balance extreme class skew."""
        assert len(inputs) == len(outputs), "inputs and outputs must have identical length"
        raw_count = len(inputs)
        if raw_count == 0:
            report = DiversityReport(0, 0, 0, 0, 0.0, {}, {}, False)
            return [], [], report

        raw_counts: Dict[str, int] = defaultdict(int)
        for y in outputs:
            raw_counts[y] += 1

        seen_exact: Set[Tuple[str, str]] = set()
        seen_shingles_by_class: Dict[str, List[Set[str]]] = defaultdict(list)
        dedup_by_class: Dict[str, List[str]] = defaultdict(list)

        exact_dups = 0
        near_dups = 0

        for x, y in zip(inputs, outputs):
            norm_x = _normalize_text(x)
            key = (norm_x, y.strip())
            if key in seen_exact:
                exact_dups += 1
                continue

            sh = _shingles(x)
            is_near_dup = False
            for prev in seen_shingles_by_class[y]:
                if _jaccard(sh, prev) >= self.near_dup_jaccard:
                    is_near_dup = True
                    break
            if is_near_dup:
                near_dups += 1
                continue

            seen_exact.add(key)
            seen_shingles_by_class[y].append(sh)
            dedup_by_class[y].append(x)

        unique_after_dedup = sum(len(v) for v in dedup_by_class.values())
        unique_ratio = unique_after_dedup / raw_count if raw_count else 0.0

        # Cap extreme class dominance so one high-volume bucket doesn't drown out rare classes
        non_empty_sizes = [len(v) for v in dedup_by_class.values() if v]
        median_size = sorted(non_empty_sizes)[len(non_empty_sizes) // 2] if non_empty_sizes else 1
        cap = max(int(median_size * self.max_per_class_ratio), 12)

        kept_x: List[str] = []
        kept_y: List[str] = []
        kept_counts: Dict[str, int] = {}

        for y, xs in sorted(dedup_by_class.items()):
            selected = xs[:cap]
            kept_counts[y] = len(selected)
            for x in selected:
                kept_x.append(x)
                kept_y.append(y)

        # Gate passes if we have meaningful diversity AND at least 2 distinct outputs (or clean single-class)
        passed = unique_ratio >= self.min_unique_ratio and len(kept_x) >= 6

        report = DiversityReport(
            raw_count=raw_count,
            kept_count=len(kept_x),
            exact_dups_removed=exact_dups,
            near_dups_removed=near_dups,
            unique_ratio=round(unique_ratio, 4),
            class_counts_raw=dict(raw_counts),
            class_counts_kept=kept_counts,
            passed_gate=passed,
        )
        return kept_x, kept_y, report

    @staticmethod
    def output_unique_ratio(outputs: Sequence[str]) -> float:
        """Measures output diversity to detect mode collapse during evaluation."""
        if not outputs:
            return 0.0
        return len(set(o.strip().lower() for o in outputs)) / len(outputs)
