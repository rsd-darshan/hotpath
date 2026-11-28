"""SQLite persistence layer (WAL mode, thread-safe, versioned cartridges) for traces, skills, and drift events."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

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
    specialist_output: str = ""
    prompt_hash: str = ""
    is_holdout: bool = False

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
    shadow_confident_samples: int = 0
    shadow_escalated_samples: int = 0
    confidence_threshold: Optional[float] = None
    min_ood_cosine: Optional[float] = None
    always_escalate_labels: List[str] = field(default_factory=list)
    version: int = 1
    canary_pct: int = 100

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SkillVersionRecord:
    id: Optional[int]
    skill_id: str
    version: int
    artifact_path: str
    artifact_size_kb: float
    prompt_hash: str
    schema_hash: str
    val_accuracy: float
    labels: List[str]
    created_at: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TraceStore:
    """Zero-dependency SQLite store with WAL mode, proper connection closing, and cartridge versioning."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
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
                    shadow_agreed INTEGER,
                    specialist_output TEXT NOT NULL DEFAULT '',
                    prompt_hash TEXT NOT NULL DEFAULT '',
                    is_holdout INTEGER NOT NULL DEFAULT 0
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
                    schema_hash TEXT NOT NULL DEFAULT 'none',
                    shadow_confident_samples INTEGER NOT NULL DEFAULT 0,
                    shadow_escalated_samples INTEGER NOT NULL DEFAULT 0,
                    confidence_threshold REAL,
                    min_ood_cosine REAL,
                    always_escalate_json TEXT NOT NULL DEFAULT '[]',
                    version INTEGER NOT NULL DEFAULT 1,
                    canary_pct INTEGER NOT NULL DEFAULT 100
                );

                CREATE TABLE IF NOT EXISTS skill_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    artifact_path TEXT NOT NULL,
                    artifact_size_kb REAL NOT NULL,
                    prompt_hash TEXT NOT NULL DEFAULT '',
                    schema_hash TEXT NOT NULL DEFAULT 'none',
                    val_accuracy REAL NOT NULL DEFAULT 0.0,
                    labels_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sv_skill ON skill_versions(skill_id, version DESC);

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
            # Safe migrations for pre-v0.4 databases
            t_cols = {r["name"] for r in conn.execute("PRAGMA table_info(traces)").fetchall()}
            if "specialist_output" not in t_cols:
                conn.execute("ALTER TABLE traces ADD COLUMN specialist_output TEXT NOT NULL DEFAULT ''")
            if "prompt_hash" not in t_cols:
                conn.execute("ALTER TABLE traces ADD COLUMN prompt_hash TEXT NOT NULL DEFAULT ''")
            if "is_holdout" not in t_cols:
                conn.execute("ALTER TABLE traces ADD COLUMN is_holdout INTEGER NOT NULL DEFAULT 0")

            s_cols = {r["name"] for r in conn.execute("PRAGMA table_info(skills)").fetchall()}
            migrations = [
                ("prompt_hash", "TEXT NOT NULL DEFAULT ''"),
                ("schema_hash", "TEXT NOT NULL DEFAULT 'none'"),
                ("shadow_confident_samples", "INTEGER NOT NULL DEFAULT 0"),
                ("shadow_escalated_samples", "INTEGER NOT NULL DEFAULT 0"),
                ("confidence_threshold", "REAL"),
                ("min_ood_cosine", "REAL"),
                ("always_escalate_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("version", "INTEGER NOT NULL DEFAULT 1"),
                ("canary_pct", "INTEGER NOT NULL DEFAULT 100"),
            ]
            for col_name, col_def in migrations:
                if col_name not in s_cols:
                    conn.execute(f"ALTER TABLE skills ADD COLUMN {col_name} {col_def}")

    def add_trace(self, rec: TraceRecord) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO traces (
                    timestamp, workflow_id, system_prompt, user_input,
                    frontier_model, frontier_output, served_by, routed_skill_id,
                    confidence, latency_ms, frontier_cost_usd, actual_cost_usd,
                    prompt_tokens, completion_tokens, shadow_skill_id,
                    shadow_output, shadow_agreed, specialist_output, prompt_hash, is_holdout
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    rec.specialist_output or "",
                    rec.prompt_hash or "",
                    int(bool(rec.is_holdout)),
                ),
            )
            return int(cur.lastrowid)

    def mark_traces_holdout(self, trace_ids: Sequence[int], is_holdout: bool = True) -> None:
        if not trace_ids:
            return
        with self._lock, self._connect() as conn:
            placeholders = ",".join("?" for _ in trace_ids)
            conn.execute(
                f"UPDATE traces SET is_holdout = ? WHERE id IN ({placeholders})",
                [int(bool(is_holdout)), *trace_ids],
            )

    def get_traces(
        self,
        workflow_id: Optional[str] = None,
        limit: int = 500,
        frontier_only: bool = False,
        holdout_only: Optional[bool] = None,
        prompt_hash: Optional[str] = None,
        after_timestamp: Optional[float] = None,
    ) -> List[TraceRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if workflow_id:
            clauses.append("workflow_id = ?")
            params.append(workflow_id)
        if frontier_only:
            clauses.append("frontier_output != ''")
        if holdout_only is True:
            clauses.append("is_holdout = 1")
        elif holdout_only is False:
            clauses.append("is_holdout = 0")
        if prompt_hash:
            clauses.append("(prompt_hash = '' OR prompt_hash = ?)")
            params.append(prompt_hash)
        if after_timestamp is not None:
            clauses.append("timestamp > ?")
            params.append(after_timestamp)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM traces {where} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_trace(r) for r in rows]

    def get_workflow_live_breakdown(self) -> List[Dict[str, Any]]:
        """Post-compile per-workflow offload, latency, and USD savings breakdown."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    t.workflow_id,
                    COALESCE(s.name, t.workflow_id) AS workflow_name,
                    COALESCE(s.status, 'uncompiled') AS status,
                    SUM(CASE WHEN t.served_by != 'frontier' THEN 1 ELSE 0 END) AS live_calls,
                    SUM(CASE WHEN t.served_by LIKE 'skill:%' THEN 1 ELSE 0 END) AS specialist_hits,
                    SUM(CASE WHEN t.served_by IN ('escalated_to_frontier', 'drift_fallback') THEN 1 ELSE 0 END) AS escalations,
                    COALESCE(AVG(CASE WHEN t.served_by LIKE 'skill:%' THEN t.latency_ms END), 0.0) AS spec_avg_ms,
                    COALESCE(SUM(CASE WHEN t.served_by != 'frontier' THEN t.frontier_cost_usd ELSE 0.0 END), 0.0) AS live_frontier_usd,
                    COALESCE(SUM(CASE WHEN t.served_by != 'frontier' THEN t.actual_cost_usd ELSE 0.0 END), 0.0) AS live_actual_usd
                FROM traces t
                LEFT JOIN skills s ON s.workflow_id = t.workflow_id
                GROUP BY t.workflow_id
                ORDER BY live_frontier_usd DESC
                """
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            live = int(d["live_calls"] or 0)
            hits = int(d["specialist_hits"] or 0)
            f_usd = float(d["live_frontier_usd"] or 0.0)
            a_usd = float(d["live_actual_usd"] or 0.0)
            saved = max(0.0, f_usd - a_usd)
            d["offload_pct"] = round((hits / live * 100.0), 1) if live > 0 else 0.0
            d["saved_usd"] = round(saved, 6)
            d["savings_pct"] = round((saved / f_usd * 100.0), 1) if f_usd > 0 else 0.0
            d["spec_avg_ms"] = round(float(d["spec_avg_ms"] or 0.0), 2)
            out.append(d)
        return out

    def get_workflow_stats(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    workflow_id,
                    MIN(system_prompt) AS system_prompt,
                    COUNT(*) AS total_calls,
                    COUNT(DISTINCT CASE WHEN frontier_output != '' THEN frontier_output END) AS distinct_outputs,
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

    def upsert_skill(self, skill: SkillRecord, record_version: bool = False) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skills (
                    skill_id, workflow_id, name, status, backend,
                    artifact_path, artifact_size_kb, labels_json,
                    train_samples_raw, train_samples_kept, unique_ratio,
                    val_accuracy, shadow_samples, shadow_agreement,
                    avg_specialist_ms, avg_frontier_ms, created_at, updated_at,
                    prompt_hash, schema_hash,
                    shadow_confident_samples, shadow_escalated_samples,
                    confidence_threshold, min_ood_cosine, always_escalate_json, version, canary_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET
                    name=excluded.name,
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
                    schema_hash=excluded.schema_hash,
                    shadow_confident_samples=excluded.shadow_confident_samples,
                    shadow_escalated_samples=excluded.shadow_escalated_samples,
                    confidence_threshold=COALESCE(excluded.confidence_threshold, skills.confidence_threshold),
                    min_ood_cosine=COALESCE(excluded.min_ood_cosine, skills.min_ood_cosine),
                    always_escalate_json=CASE
                        WHEN excluded.always_escalate_json != '[]' THEN excluded.always_escalate_json
                        ELSE skills.always_escalate_json
                    END,
                    version=excluded.version,
                    canary_pct=skills.canary_pct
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
                    skill.shadow_confident_samples,
                    skill.shadow_escalated_samples,
                    skill.confidence_threshold,
                    skill.min_ood_cosine,
                    json.dumps(skill.always_escalate_labels or []),
                    skill.version,
                    int(skill.canary_pct),
                ),
            )
            if record_version:
                conn.execute(
                    """
                    INSERT INTO skill_versions (
                        skill_id, version, artifact_path, artifact_size_kb,
                        prompt_hash, schema_hash, val_accuracy, labels_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        skill.skill_id,
                        skill.version,
                        skill.artifact_path,
                        skill.artifact_size_kb,
                        skill.prompt_hash,
                        skill.schema_hash,
                        skill.val_accuracy,
                        json.dumps(skill.labels),
                        skill.updated_at or time.time(),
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

    def max_skill_version(self, skill_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS mv FROM skill_versions WHERE skill_id = ?",
                (skill_id,),
            ).fetchone()
        return int(row["mv"]) if row else 0

    def list_skill_versions(self, skill_id: str) -> List[SkillVersionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM skill_versions WHERE skill_id = ? ORDER BY version DESC",
                (skill_id,),
            ).fetchall()
        return [
            SkillVersionRecord(
                id=r["id"],
                skill_id=r["skill_id"],
                version=r["version"],
                artifact_path=r["artifact_path"],
                artifact_size_kb=r["artifact_size_kb"],
                prompt_hash=r["prompt_hash"],
                schema_hash=r["schema_hash"],
                val_accuracy=r["val_accuracy"],
                labels=json.loads(r["labels_json"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def update_skill_status(self, skill_id: str, status: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE skills SET status = ?, updated_at = ? WHERE skill_id = ?",
                (status, time.time(), skill_id),
            )
            return cur.rowcount > 0

    def update_skill_guardrails(
        self,
        skill_id: str,
        confidence_threshold: Optional[float] = None,
        min_ood_cosine: Optional[float] = None,
        always_escalate_labels: Optional[List[str]] = None,
        canary_pct: Optional[int] = None,
    ) -> Optional[SkillRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM skills WHERE skill_id = ?", (skill_id,)).fetchone()
            if not row:
                return None
            new_conf = confidence_threshold if confidence_threshold is not None else row["confidence_threshold"]
            new_ood = min_ood_cosine if min_ood_cosine is not None else row["min_ood_cosine"]
            new_esc = (
                json.dumps(always_escalate_labels)
                if always_escalate_labels is not None
                else row["always_escalate_json"]
            )
            new_canary = int(canary_pct) if canary_pct is not None else int(row["canary_pct"])
            conn.execute(
                """
                UPDATE skills
                SET confidence_threshold = ?, min_ood_cosine = ?, always_escalate_json = ?, canary_pct = ?, updated_at = ?
                WHERE skill_id = ?
                """,
                (new_conf, new_ood, new_esc, new_canary, time.time(), skill_id),
            )
            updated = conn.execute("SELECT * FROM skills WHERE skill_id = ?", (skill_id,)).fetchone()
            return self._row_to_skill(updated) if updated else None

    def add_drift_event(self, ev: DriftEvent) -> int:
        with self._lock, self._connect() as conn:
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
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE drift_events SET resolved = 1 WHERE skill_id = ?", (skill_id,))

    def record_shadow_observation(
        self,
        skill_id: str,
        agreed: bool,
        specialist_ms: float,
        frontier_ms: float,
        confident: bool = True,
    ) -> Optional[SkillRecord]:
        """Atomic shadow telemetry update. Only confident calls count toward shadow_agreement."""
        with self._lock, self._connect() as conn:
            now = time.time()
            if confident:
                agree_val = 1.0 if agreed else 0.0
                conn.execute(
                    """
                    UPDATE skills SET
                        shadow_agreement = ((shadow_agreement * shadow_confident_samples) + ?) / (shadow_confident_samples + 1),
                        shadow_confident_samples = shadow_confident_samples + 1,
                        avg_specialist_ms = ((avg_specialist_ms * shadow_samples) + ?) / (shadow_samples + 1),
                        avg_frontier_ms = ((avg_frontier_ms * shadow_samples) + ?) / (shadow_samples + 1),
                        shadow_samples = shadow_samples + 1,
                        updated_at = ?
                    WHERE skill_id = ?
                    """,
                    (agree_val, specialist_ms, frontier_ms, now, skill_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE skills SET
                        shadow_escalated_samples = shadow_escalated_samples + 1,
                        avg_specialist_ms = ((avg_specialist_ms * shadow_samples) + ?) / (shadow_samples + 1),
                        avg_frontier_ms = ((avg_frontier_ms * shadow_samples) + ?) / (shadow_samples + 1),
                        shadow_samples = shadow_samples + 1,
                        updated_at = ?
                    WHERE skill_id = ?
                    """,
                    (specialist_ms, frontier_ms, now, skill_id),
                )
            row = conn.execute("SELECT * FROM skills WHERE skill_id = ?", (skill_id,)).fetchone()
            return self._row_to_skill(row) if row else None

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

    def prune_traces(self, older_than_days: float = 30.0, keep_min: int = 200) -> int:
        """Delete traces older than `older_than_days` (preserving the newest `keep_min` rows) and checkpoint WAL."""
        cutoff = time.time() - (max(float(older_than_days), 0.0) * 86400.0)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                DELETE FROM traces
                WHERE timestamp < ?
                  AND id NOT IN (SELECT id FROM traces ORDER BY id DESC LIMIT ?)
                """,
                (cutoff, max(int(keep_min), 0)),
            )
            deleted = int(cur.rowcount or 0)
            conn.commit()
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.OperationalError:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            return deleted

    def clear_all(self, artifacts_dir: Optional[Path] = None) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                "DELETE FROM traces; DELETE FROM skills; DELETE FROM skill_versions; DELETE FROM drift_events;"
            )
        if artifacts_dir and Path(artifacts_dir).exists():
            for p in Path(artifacts_dir).glob("skill_*"):
                try:
                    if p.is_file():
                        p.unlink()
                except OSError:
                    pass

    @staticmethod
    def _row_to_trace(r: sqlite3.Row) -> TraceRecord:
        keys = r.keys()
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
            specialist_output=r["specialist_output"] if "specialist_output" in keys else "",
            prompt_hash=r["prompt_hash"] if "prompt_hash" in keys else "",
            is_holdout=bool(r["is_holdout"]) if "is_holdout" in keys else False,
        )

    @staticmethod
    def _row_to_skill(r: sqlite3.Row) -> SkillRecord:
        keys = r.keys()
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
            shadow_confident_samples=r["shadow_confident_samples"] if "shadow_confident_samples" in keys else 0,
            shadow_escalated_samples=r["shadow_escalated_samples"] if "shadow_escalated_samples" in keys else 0,
            confidence_threshold=r["confidence_threshold"] if "confidence_threshold" in keys else None,
            min_ood_cosine=r["min_ood_cosine"] if "min_ood_cosine" in keys else None,
            always_escalate_labels=json.loads(r["always_escalate_json"]) if "always_escalate_json" in keys else [],
            version=r["version"] if "version" in keys else 1,
            canary_pct=int(r["canary_pct"]) if "canary_pct" in keys else 100,
        )
