"""SQLite persistence layer for traces, skills, drift events, and live savings."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
from pathlib import Path

from .drift import DriftEvent


def compute_workflow_signature(system_prompt: str, task_hint: str = "") -> str:
    """Deterministic fingerprint grouping repetitive agent calls."""
    if task_hint and task_hint.strip():
        key = f"key::{task_hint.strip().lower()}"
    else:
        key = " ".join((system_prompt or "").strip().lower().split())
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"wf_{digest}"


@dataclass
class TraceRecord:
    id: Optional[int]
    timestamp: float
    workflow_id: str
    system_prompt: str
    user_input: str
    frontier_model: str
    frontier_output: str
    served_by: str  # "frontier" | "skill:<id>" | "escalated_to_frontier" | "drift_fallback"
    routed_skill_id: Optional[str]
    confidence: Optional[float]
    latency_ms: float
    frontier_cost_usd: float
    actual_cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    shadow_skill_id: Optional[str] = None
    shadow_output: Optional[str] = None
    shadow_agreed: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SkillRecord:
    skill_id: str
    workflow_id: str
    name: str
    status: str  # "shadow" | "live" | "paused" | "stale"
    backend: str
    artifact_path: str
    artifact_size_kb: float
    labels: List[str]
    train_samples_raw: int
    train_samples_kept: int
    unique_ratio: float
    val_accuracy: float
    shadow_samples: int
    shadow_agreement: float
    avg_specialist_ms: float
    avg_frontier_ms: float
    created_at: float
    updated_at: float
    prompt_hash: str = ""
    schema_hash: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TraceStore:
    """Zero-dependency SQLite store for traces, skill registry, drift events, and savings."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    workflow_id TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    user_input TEXT NOT NULL,
                    frontier_model TEXT NOT NULL,
                    frontier_output TEXT NOT NULL,
                    served_by TEXT NOT NULL,
                    routed_skill_id TEXT,
                    confidence REAL,
                    latency_ms REAL NOT NULL,
                    frontier_cost_usd REAL NOT NULL,
                    actual_cost_usd REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    shadow_skill_id TEXT,
                    shadow_output TEXT,
                    shadow_agreed INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_traces_wf ON traces(workflow_id);
                CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(timestamp DESC);

                CREATE TABLE IF NOT EXISTS skills (
                    skill_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    artifact_size_kb REAL NOT NULL,
                    labels_json TEXT NOT NULL,
                    train_samples_raw INTEGER NOT NULL,
                    train_samples_kept INTEGER NOT NULL,
                    unique_ratio REAL NOT NULL,
                    val_accuracy REAL NOT NULL,
                    shadow_samples INTEGER NOT NULL DEFAULT 0,
                    shadow_agreement REAL NOT NULL DEFAULT 0.0,
                    avg_specialist_ms REAL NOT NULL DEFAULT 0.0,
                    avg_frontier_ms REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    prompt_hash TEXT NOT NULL DEFAULT '',
                    schema_hash TEXT NOT NULL DEFAULT 'none'
                );

                CREATE TABLE IF NOT EXISTS drift_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    skill_id TEXT NOT NULL,
                    workflow_key TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    old_prompt_hash TEXT NOT NULL,
                    new_prompt_hash TEXT NOT NULL,
                    old_schema_hash TEXT NOT NULL,
                    new_schema_hash TEXT NOT NULL,
                    resolved INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            # Safe schema migration for existing v0.1 databases
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(skills)").fetchall()}
            if "prompt_hash" not in cols:
                conn.execute("ALTER TABLE skills ADD COLUMN prompt_hash TEXT NOT NULL DEFAULT ''")
            if "schema_hash" not in cols:
                conn.execute("ALTER TABLE skills ADD COLUMN schema_hash TEXT NOT NULL DEFAULT 'none'")

    def add_trace(self, rec: TraceRecord) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO traces (
                    timestamp, workflow_id, system_prompt, user_input,
                    frontier_model, frontier_output, served_by, routed_skill_id,
                    confidence, latency_ms, frontier_cost_usd, actual_cost_usd,
                    prompt_tokens, completion_tokens, shadow_skill_id,
                    shadow_output, shadow_agreed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.timestamp or time.time(),
                    rec.workflow_id,
                    rec.system_prompt,
                    rec.user_input,
                    rec.frontier_model,
                    rec.frontier_output,
                    rec.served_by,
                    rec.routed_skill_id,
                    rec.confidence,
                    rec.latency_ms,
                    rec.frontier_cost_usd,
                    rec.actual_cost_usd,
                    rec.prompt_tokens,
                    rec.completion_tokens,
                    rec.shadow_skill_id,
                    rec.shadow_output,
                    None if rec.shadow_agreed is None else int(rec.shadow_agreed),
                ),
            )
            return int(cur.lastrowid)

    def get_traces(
        self,
        workflow_id: Optional[str] = None,
        limit: int = 500,
        frontier_only: bool = False,
    ) -> List[TraceRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if workflow_id:
            clauses.append("workflow_id = ?")
            params.append(workflow_id)
        if frontier_only:
            clauses.append("frontier_output != ''")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM traces {where} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_trace(r) for r in rows]

    def get_workflow_stats(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    workflow_id,
                    MIN(system_prompt) AS system_prompt,
                    COUNT(*) AS total_calls,
                    COUNT(DISTINCT frontier_output) AS distinct_outputs,
                    SUM(frontier_cost_usd) AS total_frontier_cost,
                    SUM(actual_cost_usd) AS total_actual_cost,
                    AVG(latency_ms) AS avg_latency_ms,
                    SUM(CASE WHEN served_by LIKE 'skill:%' THEN 1 ELSE 0 END) AS specialist_calls,
                    SUM(CASE WHEN served_by = 'escalated_to_frontier' THEN 1 ELSE 0 END) AS escalated_calls
                FROM traces
                GROUP BY workflow_id
                ORDER BY total_frontier_cost DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_skill(self, skill: SkillRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skills (
                    skill_id, workflow_id, name, status, backend,
                    artifact_path, artifact_size_kb, labels_json,
                    train_samples_raw, train_samples_kept, unique_ratio,
                    val_accuracy, shadow_samples, shadow_agreement,
                    avg_specialist_ms, avg_frontier_ms, created_at, updated_at,
                    prompt_hash, schema_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET
                    status=excluded.status,
                    artifact_path=excluded.artifact_path,
                    artifact_size_kb=excluded.artifact_size_kb,
                    labels_json=excluded.labels_json,
                    train_samples_raw=excluded.train_samples_raw,
                    train_samples_kept=excluded.train_samples_kept,
                    unique_ratio=excluded.unique_ratio,
                    val_accuracy=excluded.val_accuracy,
                    shadow_samples=excluded.shadow_samples,
                    shadow_agreement=excluded.shadow_agreement,
                    avg_specialist_ms=excluded.avg_specialist_ms,
                    avg_frontier_ms=excluded.avg_frontier_ms,
                    updated_at=excluded.updated_at,
                    prompt_hash=excluded.prompt_hash,
                    schema_hash=excluded.schema_hash
                """,
                (
                    skill.skill_id,
                    skill.workflow_id,
                    skill.name,
                    skill.status,
                    skill.backend,
                    skill.artifact_path,
                    skill.artifact_size_kb,
                    json.dumps(skill.labels),
                    skill.train_samples_raw,
                    skill.train_samples_kept,
                    skill.unique_ratio,
                    skill.val_accuracy,
                    skill.shadow_samples,
                    skill.shadow_agreement,
                    skill.avg_specialist_ms,
                    skill.avg_frontier_ms,
                    skill.created_at,
                    skill.updated_at,
                    skill.prompt_hash,
                    skill.schema_hash,
                ),
            )

    def get_skill(self, skill_id: str) -> Optional[SkillRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM skills WHERE skill_id = ?", (skill_id,)).fetchone()
        return self._row_to_skill(row) if row else None

    def get_skill_by_workflow(self, workflow_id: str) -> Optional[SkillRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM skills WHERE workflow_id = ?", (workflow_id,)).fetchone()
        return self._row_to_skill(row) if row else None

    def list_skills(self) -> List[SkillRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM skills ORDER BY created_at ASC").fetchall()
        return [self._row_to_skill(r) for r in rows]

    def update_skill_status(self, skill_id: str, status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE skills SET status = ?, updated_at = ? WHERE skill_id = ?",
                (status, time.time(), skill_id),
            )
            return cur.rowcount > 0

    def add_drift_event(self, ev: DriftEvent) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO drift_events (
                    timestamp, skill_id, workflow_key, reason,
                    old_prompt_hash, new_prompt_hash, old_schema_hash, new_schema_hash, resolved
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.timestamp or time.time(),
                    ev.skill_id,
                    ev.workflow_key,
                    ev.reason,
                    ev.old_prompt_hash,
                    ev.new_prompt_hash,
                    ev.old_schema_hash,
                    ev.new_schema_hash,
                    int(ev.resolved),
                ),
            )
            return int(cur.lastrowid)

    def list_drift_events(self, unresolved_only: bool = False, limit: int = 20) -> List[DriftEvent]:
        where = "WHERE resolved = 0" if unresolved_only else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM drift_events {where} ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            DriftEvent(
                id=r["id"],
                timestamp=r["timestamp"],
                skill_id=r["skill_id"],
                workflow_key=r["workflow_key"],
                reason=r["reason"],
                old_prompt_hash=r["old_prompt_hash"],
                new_prompt_hash=r["new_prompt_hash"],
                old_schema_hash=r["old_schema_hash"],
                new_schema_hash=r["new_schema_hash"],
                resolved=bool(r["resolved"]),
            )
            for r in rows
        ]

    def resolve_drift_for_skill(self, skill_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE drift_events SET resolved = 1 WHERE skill_id = ?", (skill_id,))

    def record_shadow_observation(
        self,
        skill_id: str,
        agreed: bool,
        specialist_ms: float,
        frontier_ms: float,
    ) -> Optional[SkillRecord]:
        skill = self.get_skill(skill_id)
        if not skill:
            return None
        n = skill.shadow_samples
        new_n = n + 1
        new_agree = ((skill.shadow_agreement * n) + (1.0 if agreed else 0.0)) / new_n
        new_spec_ms = ((skill.avg_specialist_ms * n) + specialist_ms) / new_n
        new_front_ms = ((skill.avg_frontier_ms * n) + frontier_ms) / new_n
        skill.shadow_samples = new_n
        skill.shadow_agreement = new_agree
        skill.avg_specialist_ms = new_spec_ms
        skill.avg_frontier_ms = new_front_ms
        skill.updated_at = time.time()
        self.upsert_skill(skill)
        return skill

    def summary_metrics(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(frontier_cost_usd), 0.0) AS baseline_cost_usd,
                    COALESCE(SUM(actual_cost_usd), 0.0) AS actual_cost_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(SUM(CASE WHEN served_by LIKE 'skill:%' THEN 1 ELSE 0 END), 0) AS specialist_hits,
                    COALESCE(SUM(CASE WHEN served_by IN ('escalated_to_frontier', 'drift_fallback') THEN 1 ELSE 0 END), 0) AS safe_escalations,
                    COALESCE(AVG(CASE WHEN served_by LIKE 'skill:%' THEN latency_ms END), 0.0) AS specialist_avg_ms,
                    COALESCE(AVG(CASE WHEN served_by NOT LIKE 'skill:%' THEN latency_ms END), 0.0) AS frontier_avg_ms,
                    COALESCE(SUM(CASE WHEN served_by != 'frontier' THEN frontier_cost_usd ELSE 0.0 END), 0.0) AS live_baseline_usd,
                    COALESCE(SUM(CASE WHEN served_by != 'frontier' THEN actual_cost_usd ELSE 0.0 END), 0.0) AS live_actual_usd,
                    COALESCE(SUM(CASE WHEN served_by != 'frontier' THEN 1 ELSE 0 END), 0) AS live_total_calls
                FROM traces
                """
            ).fetchone()
            drift_count = conn.execute("SELECT COUNT(*) FROM drift_events WHERE resolved = 0").fetchone()[0]

        d = dict(row)
        baseline = float(d["baseline_cost_usd"])
        actual = float(d["actual_cost_usd"])
        saved = max(0.0, baseline - actual)
        d["saved_usd"] = saved
        d["savings_pct"] = (saved / baseline * 100.0) if baseline > 0 else 0.0

        # Post-compilation live savings (excluding initial cold-start frontier recording traces)
        live_base = float(d["live_baseline_usd"])
        live_act = float(d["live_actual_usd"])
        live_saved = max(0.0, live_base - live_act)
        live_calls = int(d["live_total_calls"])
        d["live_saved_usd"] = live_saved
        d["live_savings_pct"] = (live_saved / live_base * 100.0) if live_base > 0 else 0.0
        d["live_offload_pct"] = (int(d["specialist_hits"]) / live_calls * 100.0) if live_calls > 0 else 0.0

        total = int(d["total_requests"])
        d["offload_pct"] = (int(d["specialist_hits"]) / total * 100.0) if total > 0 else 0.0
        d["open_drift_alerts"] = int(drift_count)
        return d

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.executescript("DELETE FROM traces; DELETE FROM skills; DELETE FROM drift_events;")

    @staticmethod
    def _row_to_trace(r: sqlite3.Row) -> TraceRecord:
        return TraceRecord(
            id=r["id"],
            timestamp=r["timestamp"],
            workflow_id=r["workflow_id"],
            system_prompt=r["system_prompt"],
            user_input=r["user_input"],
            frontier_model=r["frontier_model"],
            frontier_output=r["frontier_output"],
            served_by=r["served_by"],
            routed_skill_id=r["routed_skill_id"],
            confidence=r["confidence"],
            latency_ms=r["latency_ms"],
            frontier_cost_usd=r["frontier_cost_usd"],
            actual_cost_usd=r["actual_cost_usd"],
            prompt_tokens=r["prompt_tokens"],
            completion_tokens=r["completion_tokens"],
            shadow_skill_id=r["shadow_skill_id"],
            shadow_output=r["shadow_output"],
            shadow_agreed=None if r["shadow_agreed"] is None else bool(r["shadow_agreed"]),
        )

    @staticmethod
    def _row_to_skill(r: sqlite3.Row) -> SkillRecord:
        return SkillRecord(
            skill_id=r["skill_id"],
            workflow_id=r["workflow_id"],
            name=r["name"],
            status=r["status"],
            backend=r["backend"],
            artifact_path=r["artifact_path"],
            artifact_size_kb=r["artifact_size_kb"],
            labels=json.loads(r["labels_json"]),
            train_samples_raw=r["train_samples_raw"],
            train_samples_kept=r["train_samples_kept"],
            unique_ratio=r["unique_ratio"],
            val_accuracy=r["val_accuracy"],
            shadow_samples=r["shadow_samples"],
            shadow_agreement=r["shadow_agreement"],
            avg_specialist_ms=r["avg_specialist_ms"],
            avg_frontier_ms=r["avg_frontier_ms"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            prompt_hash=r["prompt_hash"],
            schema_hash=r["schema_hash"],
        )
