"""Configuration and cost models for Hotpath."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class ModelPricing:
    """Per-1M-token USD pricing for cost-savings accounting."""
    input_per_1m: float
    output_per_1m: float

    def estimate_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000.0) * self.input_per_1m
            + (completion_tokens / 1_000_000.0) * self.output_per_1m
        )


DEFAULT_PRICING: Dict[str, ModelPricing] = {
    # Frontier reference pricing (USD per 1M tokens)
    "gpt-4o": ModelPricing(2.50, 10.00),
    "gpt-5": ModelPricing(3.00, 12.00),
    "claude-sonnet": ModelPricing(3.00, 15.00),
    "claude-3-5-sonnet": ModelPricing(3.00, 15.00),
    "claude-opus": ModelPricing(15.00, 75.00),
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    # Compiled local specialist cost equivalent (amortized single-GPU / CPU serving)
    "hotpath-specialist": ModelPricing(0.03, 0.06),
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass
class HotpathConfig:
    """Runtime and compiler configuration."""
    data_dir: Path = field(default_factory=lambda: Path("hotpath_data"))
    db_path: Path | None = None
    artifacts_dir: Path | None = None

    # Upstream frontier OpenAI & Anthropic endpoints (caller Authorization / x-api-key forwarded first)
    upstream_base_url: str = "https://api.openai.com/v1"
    upstream_api_key: str = ""
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_api_key: str = ""
    default_frontier_model: str = "gpt-4o"

    # Security & deployment controls
    admin_token: str = field(default_factory=lambda: os.environ.get("HOTPATH_ADMIN_TOKEN", ""))
    drift_webhook_url: str = field(default_factory=lambda: os.environ.get("HOTPATH_DRIFT_WEBHOOK_URL", ""))
    allow_mock_frontier: bool = field(default_factory=lambda: _env_bool("HOTPATH_ALLOW_MOCK", True))
    allow_demo_endpoints: bool = field(default_factory=lambda: _env_bool("HOTPATH_DEMO_MODE", True))
    isolate_demo_sessions: bool = field(default_factory=lambda: _env_bool("HOTPATH_PUBLIC_DEMO_ISOLATION", False))
    max_demo_sessions: int = 24
    allow_server_key_fallback: bool = field(default_factory=lambda: _env_bool("HOTPATH_SERVER_KEY_FALLBACK", False))
    max_request_bytes: int = 4_000_000

    # Hotpath detection thresholds
    min_traces_to_detect: int = 25
    min_label_coverage: float = 0.85
    max_distinct_outputs: int = 32

    # Anti-collapse diversity filter
    max_duplicate_ratio: float = 0.15
    min_unique_ratio: float = 0.35
    near_dup_jaccard: float = 0.88

    # Specialist compiler hyperparameters
    feature_dim: int = 2048
    hidden_dim: int = 128
    train_epochs: int = 24
    batch_size: int = 32
    learning_rate: float = 3e-3
    seed: int = 42

    # Continual Bouncer (Clamped Decoupled Post-Step Fisher)
    router_fisher_lambda: float = 40.0
    router_fisher_max_pull: float = 0.85
    confidence_threshold: float = 0.80
    max_normalized_entropy: float = 0.45
    min_ood_cosine: float = 0.25

    # Shadow evaluation promotion gate
    shadow_min_samples: int = 16
    shadow_min_agreement: float = 0.96

    # Pricing table
    pricing: Dict[str, ModelPricing] = field(default_factory=lambda: dict(DEFAULT_PRICING))

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        if self.db_path is None:
            self.db_path = self.data_dir / "hotpath.db"
        else:
            self.db_path = Path(self.db_path)
        if self.artifacts_dir is None:
            self.artifacts_dir = self.data_dir / "cartridges"
        else:
            self.artifacts_dir = Path(self.artifacts_dir)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def price_for(self, model_name: str) -> ModelPricing:
        key = model_name.lower()
        for k, v in self.pricing.items():
            if k in key:
                return v
        return self.pricing["gpt-4o"]
