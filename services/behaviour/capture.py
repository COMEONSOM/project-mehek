# services/behaviour/capture.py
"""
Lightweight SQLite-backed Behavioural Capture Engine.

Collects, structures, and stores interaction metadata with privacy controls
(no raw transcripts retained by default, sensitive token redaction, and
configurable retention).
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs.settings import settings

logger = logging.getLogger(__name__)

_CORRECTION_RE = re.compile(
    r"\b(no|not that|actually|i meant|i mean|wrong|correction|instead|stop)\b",
    re.I,
)
_SENSITIVE_RE = re.compile(
    r"(?i)\b(password|passwd|secret|api[_-]?key|token|pin|cvv)\s*[:=]?\s*\S+"
)


@dataclass
class InteractionRecord:
    session_id: str
    normalized_intent: str
    command_signature: str
    action_name: str = ""
    action_params: Dict[str, Any] = field(default_factory=dict)
    status: str = "success"
    first_attempt_success: bool = True
    is_correction: bool = False
    response_time_ms: float = 0.0
    execution_time_ms: float = 0.0
    app_name: str = ""
    error_message: str = ""
    raw_command: Optional[str] = None
    timestamp: str = ""


class BehaviouralCaptureEngine:
    """
    Stores structured interaction metadata in SQLite for analytics and personalization.
    """

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        *,
        retention_days: Optional[int] = None,
        store_raw_transcripts: Optional[bool] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else settings.behaviour_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_days = (
            retention_days if retention_days is not None else settings.behaviour_retention_days
        )
        self.store_raw_transcripts = (
            store_raw_transcripts
            if store_raw_transcripts is not None
            else settings.store_raw_transcripts
        )
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    normalized_intent TEXT NOT NULL,
                    command_signature TEXT NOT NULL,
                    raw_command TEXT,
                    action_name TEXT NOT NULL DEFAULT '',
                    action_params_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'success',
                    first_attempt_success INTEGER NOT NULL DEFAULT 1,
                    is_correction INTEGER NOT NULL DEFAULT 0,
                    response_time_ms REAL NOT NULL DEFAULT 0.0,
                    execution_time_ms REAL NOT NULL DEFAULT 0.0,
                    app_name TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    execution_source TEXT NOT NULL DEFAULT 'gemini_chat',
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    matched_entity TEXT NOT NULL DEFAULT '',
                    matched_alias TEXT NOT NULL DEFAULT '',
                    similarity_score REAL NOT NULL DEFAULT 0.0,
                    context_used INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_interactions_ts ON interactions(timestamp);
                CREATE INDEX IF NOT EXISTS idx_interactions_intent ON interactions(normalized_intent);
                CREATE INDEX IF NOT EXISTS idx_interactions_action ON interactions(action_name);

                CREATE TABLE IF NOT EXISTS workflow_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    workflow_signature TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    reused INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    is_explicit INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'user',
                    observations INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing databases
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(interactions)").fetchall()
            }
            if "execution_source" not in cols:
                conn.execute(
                    "ALTER TABLE interactions ADD COLUMN execution_source TEXT NOT NULL DEFAULT 'gemini_chat'"
                )
            if "fallback_used" not in cols:
                conn.execute(
                    "ALTER TABLE interactions ADD COLUMN fallback_used INTEGER NOT NULL DEFAULT 0"
                )
            for col_name, col_def in (
                ("matched_entity", "TEXT NOT NULL DEFAULT ''"),
                ("matched_alias", "TEXT NOT NULL DEFAULT ''"),
                ("similarity_score", "REAL NOT NULL DEFAULT 0.0"),
                ("context_used", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE interactions ADD COLUMN {col_name} {col_def}")

    # ------------------------------------------------------------------ #
    # Recording API                                                      #
    # ------------------------------------------------------------------ #

    def record_interaction(
        self,
        *,
        session_id: str,
        user_command: str,
        normalized_intent: str = "",
        action_name: str = "",
        action_params: Optional[Dict[str, Any]] = None,
        status: str = "success",
        first_attempt_success: bool = True,
        is_correction: Optional[bool] = None,
        response_time_ms: float = 0.0,
        execution_time_ms: float = 0.0,
        app_name: str = "",
        error_message: str = "",
        execution_source: str = "gemini_chat",
        fallback_used: bool = False,
        matched_entity: str = "",
        matched_alias: str = "",
        similarity_score: float = 0.0,
        context_used: bool = False,
    ) -> int:
        """Record a single user interaction without storing raw sensitive content."""
        now_iso = self._now_iso()
        sanitized_params = self._sanitize_params(action_params or {})
        detected_correction = (
            is_correction
            if is_correction is not None
            else bool(_CORRECTION_RE.search(user_command or ""))
        )
        sig = self.normalize_command(user_command)
        intent = normalized_intent or self.infer_intent(user_command, action_name=action_name)
        stored_raw = (
            self._redact_sensitive(user_command) if self.store_raw_transcripts else None
        )

        resolved_app = app_name or str(sanitized_params.get("app_name", "") or "")

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO interactions (
                    session_id, timestamp, normalized_intent, command_signature,
                    raw_command, action_name, action_params_json, status,
                    first_attempt_success, is_correction, response_time_ms,
                    execution_time_ms, app_name, error_message, execution_source,
                    fallback_used, matched_entity, matched_alias,
                    similarity_score, context_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now_iso,
                    intent,
                    sig,
                    stored_raw,
                    action_name,
                    json.dumps(sanitized_params, ensure_ascii=False),
                    status,
                    1 if first_attempt_success else 0,
                    1 if detected_correction else 0,
                    float(response_time_ms),
                    float(execution_time_ms),
                    resolved_app,
                    self._redact_sensitive(error_message),
                    execution_source,
                    1 if fallback_used else 0,
                    matched_entity,
                    matched_alias,
                    float(similarity_score),
                    1 if context_used else 0,
                ),
            )
            return int(cursor.lastrowid or 0)

    def record_workflow(
        self,
        *,
        session_id: str,
        actions: List[str],
        reused: bool = False,
    ) -> int:
        """Record a multi-action workflow sequence (2+ actions)."""
        cleaned = [a.strip() for a in actions if a and a.strip()]
        if len(cleaned) < 2:
            return 0
        signature = " -> ".join(cleaned)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO workflow_events (
                    session_id, timestamp, workflow_signature, steps_json, reused
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    self._now_iso(),
                    signature,
                    json.dumps(cleaned),
                    1 if reused else 0,
                ),
            )
            return int(cursor.lastrowid or 0)

    def record_preference(
        self,
        *,
        key: str,
        value: str,
        is_explicit: bool = True,
        confidence: float = 1.0,
        source: str = "user",
    ) -> None:
        """
        Store a user preference, explicitly distinguishing stated preferences
        from inferred behavioural patterns.
        """
        norm_key = key.strip().lower()
        if not norm_key:
            return
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT is_explicit, observations FROM preferences WHERE key = ?",
                (norm_key,),
            ).fetchone()

            if existing and existing["is_explicit"] == 1 and not is_explicit:
                # Never overwrite an explicit preference with an inferred one
                return

            obs = (int(existing["observations"]) + 1) if existing else 1
            conn.execute(
                """
                INSERT INTO preferences (
                    key, value, is_explicit, confidence, source, observations, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    is_explicit = excluded.is_explicit,
                    confidence = excluded.confidence,
                    source = excluded.source,
                    observations = ?,
                    updated_at = excluded.updated_at
                """,
                (
                    norm_key,
                    str(value).strip(),
                    1 if is_explicit else 0,
                    float(confidence),
                    source,
                    obs,
                    self._now_iso(),
                    obs,
                ),
            )

    # ------------------------------------------------------------------ #
    # Query & Privacy Controls                                           #
    # ------------------------------------------------------------------ #

    def get_interactions(self, *, limit: int = 500) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interactions ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_workflows(self, *, limit: int = 500) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workflow_events ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_preferences(self, *, explicit_only: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM preferences"
        if explicit_only:
            sql += " WHERE is_explicit = 1"
        sql += " ORDER BY updated_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def purge_expired(self, *, retention_days: Optional[int] = None) -> int:
        """Delete interaction and workflow records older than retention_days."""
        days = retention_days if retention_days is not None else self.retention_days
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, days))).isoformat()
        with self._connect() as conn:
            c1 = conn.execute("DELETE FROM interactions WHERE timestamp < ?", (cutoff,))
            c2 = conn.execute("DELETE FROM workflow_events WHERE timestamp < ?", (cutoff,))
            return (c1.rowcount or 0) + (c2.rowcount or 0)

    def clear_all(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                "DELETE FROM interactions; DELETE FROM workflow_events; DELETE FROM preferences;"
            )

    # ------------------------------------------------------------------ #
    # Normalization & Redaction                                          #
    # ------------------------------------------------------------------ #

    @classmethod
    def normalize_command(cls, text: str) -> str:
        redacted = cls._redact_sensitive(text or "")
        cleaned = re.sub(r"[^a-z0-9\s]", " ", redacted.lower())
        return " ".join(cleaned.split())[:120]

    @classmethod
    def infer_intent(cls, text: str, *, action_name: str = "") -> str:
        if action_name:
            return action_name.strip().lower()
        norm = cls.normalize_command(text)
        if not norm:
            return "empty"
        words = norm.split()[:4]
        return "_".join(words)

    @staticmethod
    def _redact_sensitive(text: str) -> str:
        if not text:
            return ""
        return _SENSITIVE_RE.sub(r"\1=[REDACTED]", text)

    @classmethod
    def _sanitize_params(cls, params: Dict[str, Any]) -> Dict[str, Any]:
        sanitized: Dict[str, Any] = {}
        sensitive_keys = {"password", "passwd", "secret", "api_key", "token", "content"}
        for k, v in params.items():
            kl = str(k).lower()
            if kl in sensitive_keys:
                sanitized[k] = "[REDACTED]"
            elif isinstance(v, str):
                sanitized[k] = cls._redact_sensitive(v)[:200]
            else:
                sanitized[k] = v
        return sanitized

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
