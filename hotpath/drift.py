"""Prompt & JSON-schema drift detection and automatic stale-cartridge invalidation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


def hash_prompt(system_prompt: str) -> str:
    norm = " ".join((system_prompt or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def hash_schema(schema: Optional[Dict[str, Any]]) -> str:
    if not schema:
        return "none"
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class DriftEvent:
    id: Optional[int]
    timestamp: float
    skill_id: str
    workflow_key: str
    reason: str
    old_prompt_hash: str
    new_prompt_hash: str
    old_schema_hash: str
    new_schema_hash: str
    resolved: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DriftDetector:
    """Detects prompt or JSON-schema changes and triggers fail-safe invalidation to Frontier."""

    def check(
        self,
        skill_id: str,
        workflow_key: str,
        compiled_prompt_hash: str,
        compiled_schema_hash: str,
        incoming_system_prompt: str,
        incoming_schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[DriftEvent]:
        new_p = hash_prompt(incoming_system_prompt)
        new_s = hash_schema(incoming_schema)

        reasons = []
        if compiled_prompt_hash and incoming_system_prompt.strip() and new_p != compiled_prompt_hash:
            reasons.append("system_prompt_changed")
        if compiled_schema_hash and compiled_schema_hash != "none" and new_s != compiled_schema_hash:
            reasons.append("json_schema_changed")

        if not reasons:
            return None

        return DriftEvent(
            id=None,
            timestamp=time.time(),
            skill_id=skill_id,
            workflow_key=workflow_key,
            reason="+".join(reasons),
            old_prompt_hash=compiled_prompt_hash,
            new_prompt_hash=new_p,
            old_schema_hash=compiled_schema_hash,
            new_schema_hash=new_s,
            resolved=False,
        )
