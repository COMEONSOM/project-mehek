# services/oblique/experience_memory.py
"""
Oblique AI Experience Memory, Procedural Skill Library & Cloud Distillation.

Stores verified successful executions (episodic_memory), failure patterns
(failure_memory), reusable skills (skill_library), and sanitized future
training examples (training_dataset) in SQLite.

When Groq or Gemini solves an unfamiliar task using validated tools and the
execution is verified successful, Oblique AI distills that experience into
local memory so future similar commands execute locally with zero cloud calls.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from configs.settings import settings

_SENSITIVE_RE = re.compile(
    r"(gsk_[A-Za-z0-9_]+|AIza[A-Za-z0-9_\-]+|sk-[A-Za-z0-9_\-]+|bearer\s+[A-Za-z0-9._\-]+|password\s*[:=]\s*\S+)",
    re.IGNORECASE,
)

# Never auto-replay destructive actions from experience memory alone.
_DESTRUCTIVE_TOOLS = frozenset(
    {
        "delete_file",
        "move_file",
        "lock_workstation",
        "run_powershell",
        "run_shell",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return " ".join(cleaned.split())


_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "this", "that", "these", "those", "my", "your", "our", "their", "it",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "about",
        "can", "could", "would", "should", "will", "do", "does", "did",
        "please", "tell", "me", "check", "show", "get", "give", "find",
        "right", "now", "currently", "today",
    }
)


def _tokenize(text: str) -> List[str]:
    tokens = [t for t in _normalize_text(text).split() if t]
    content = [t for t in tokens if t not in _STOPWORDS]
    return content if content else tokens


def _sanitize_text(text: str) -> str:
    return _SENSITIVE_RE.sub("[REDACTED]", text or "")


def _sanitize_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (data or {}).items():
        if isinstance(v, str):
            out[k] = _sanitize_text(v)
        elif isinstance(v, dict):
            out[k] = _sanitize_dict(v)
        else:
            out[k] = v
    return out


@dataclass
class ExperienceMatch:
    episode_id: int
    normalized_command: str
    tool_name: str
    tool_args: Dict[str, Any]
    score: float
    source_provider: str


class ObliqueExperienceMemory:
    """SQLite-backed episodic, failure, procedural, and training-dataset memory."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else settings.behaviour_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    raw_command TEXT NOT NULL,
                    normalized_command TEXT NOT NULL,
                    intent_action TEXT,
                    intent_target TEXT,
                    tool_name TEXT NOT NULL,
                    tool_args_json TEXT NOT NULL,
                    execution_source TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    verified INTEGER NOT NULL,
                    result_summary TEXT,
                    reuse_count INTEGER NOT NULL DEFAULT 0,
                    last_reused_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_episodic_norm
                    ON episodic_memory(normalized_command);

                CREATE TABLE IF NOT EXISTS failure_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    raw_command TEXT NOT NULL,
                    normalized_command TEXT NOT NULL,
                    tool_name TEXT,
                    error_message TEXT NOT NULL,
                    recovery_action TEXT,
                    resolved INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS skill_library (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_name TEXT NOT NULL UNIQUE,
                    pattern TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    tool_args_template_json TEXT NOT NULL,
                    source_provider TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 1,
                    fail_count INTEGER NOT NULL DEFAULT 0,
                    verified INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_dataset (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    instruction TEXT NOT NULL,
                    intent_json TEXT,
                    tool_calls_json TEXT NOT NULL,
                    expected_outcome TEXT,
                    source_provider TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 1,
                    approved INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS profile_memory_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    superseded INTEGER NOT NULL DEFAULT 0,
                    superseded_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_profile_audit_key
                    ON profile_memory_audit(fact_key, superseded);
                """
            )

    def record_success(
        self,
        *,
        raw_command: str,
        tool_name: str,
        tool_args: Optional[Dict[str, Any]] = None,
        execution_source: str = "oblique_ai",
        verified: bool = True,
        result_summary: str = "",
        intent_action: str = "",
        intent_target: str = "",
    ) -> int:
        safe_raw = _sanitize_text(raw_command)
        norm = _normalize_text(safe_raw)
        safe_args = _sanitize_dict(tool_args or {})
        safe_summary = _sanitize_text(result_summary)[:400]
        now = _now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodic_memory (
                    created_at, raw_command, normalized_command,
                    intent_action, intent_target, tool_name, tool_args_json,
                    execution_source, success, verified, result_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    now,
                    safe_raw,
                    norm,
                    intent_action,
                    intent_target,
                    tool_name,
                    json.dumps(safe_args, ensure_ascii=False),
                    execution_source,
                    1 if verified else 0,
                    safe_summary,
                ),
            )
            return int(cur.lastrowid or 0)

    def record_failure(
        self,
        *,
        raw_command: str,
        tool_name: Optional[str],
        error_message: str,
        recovery_action: Optional[str] = None,
        resolved: bool = False,
    ) -> int:
        norm = _normalize_text(raw_command)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO failure_memory (
                    created_at, raw_command, normalized_command,
                    tool_name, error_message, recovery_action, resolved
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _now_iso(),
                    _sanitize_text(raw_command),
                    norm,
                    tool_name,
                    _sanitize_text(error_message)[:500],
                    recovery_action,
                    1 if resolved else 0,
                ),
            )
            return int(cur.lastrowid or 0)

    def distill_cloud_experience(
        self,
        *,
        raw_command: str,
        tool_name: str,
        tool_args: Optional[Dict[str, Any]],
        source_provider: str,
        result_summary: str,
        verified: bool = True,
    ) -> Optional[int]:
        """
        Distill a verified successful Groq/Gemini tool execution into Oblique AI's
        local episodic memory, skill library, and sanitized training dataset.
        """
        if not verified or not raw_command.strip() or not tool_name.strip():
            return None
        if tool_name in _DESTRUCTIVE_TOOLS:
            return None

        safe_raw = _sanitize_text(raw_command)
        norm = _normalize_text(safe_raw)
        if not norm:
            return None

        episode_id = self.record_success(
            raw_command=raw_command,
            tool_name=tool_name,
            tool_args=tool_args,
            execution_source=source_provider,
            verified=True,
            result_summary=result_summary,
        )

        safe_args = _sanitize_dict(tool_args or {})
        skill_name = f"{tool_name}:{norm[:64]}"
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skill_library (
                    skill_name, pattern, tool_name, tool_args_template_json,
                    source_provider, success_count, fail_count, verified, updated_at
                ) VALUES (?, ?, ?, ?, ?, 1, 0, 1, ?)
                ON CONFLICT(skill_name) DO UPDATE SET
                    success_count = success_count + 1,
                    updated_at = excluded.updated_at
                """,
                (
                    skill_name,
                    norm,
                    tool_name,
                    json.dumps(safe_args, ensure_ascii=False),
                    source_provider,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO training_dataset (
                    created_at, instruction, intent_json, tool_calls_json,
                    expected_outcome, source_provider, verified, approved
                ) VALUES (?, ?, ?, ?, ?, ?, 1, 1)
                """,
                (
                    now,
                    _sanitize_text(raw_command),
                    json.dumps({"normalized": norm}, ensure_ascii=False),
                    json.dumps([{"name": tool_name, "arguments": safe_args}], ensure_ascii=False),
                    _sanitize_text(result_summary)[:300],
                    source_provider,
                ),
            )
        return episode_id

    def retrieve_similar_experience(
        self,
        command: str,
        *,
        min_score: float = 0.72,
    ) -> Optional[ExperienceMatch]:
        """
        Retrieve the best verified local/distilled experience for a command
        using TF-IDF-weighted token overlap + sequence similarity.
        """
        norm = _normalize_text(command)
        q_tokens = _tokenize(command)
        if not norm or not q_tokens:
            return None

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, normalized_command, tool_name, tool_args_json,
                       execution_source, reuse_count
                FROM episodic_memory
                WHERE success = 1 AND verified = 1
                ORDER BY id DESC
                LIMIT 300
                """
            ).fetchall()

        if not rows:
            return None

        # Compute lightweight IDF weights across stored episodes
        doc_freq: Counter[str] = Counter()
        parsed_docs: List[tuple[sqlite3.Row, List[str]]] = []
        for row in rows:
            tokens = _tokenize(row["normalized_command"])
            if not tokens:
                continue
            parsed_docs.append((row, tokens))
            for tok in set(tokens):
                doc_freq[tok] += 1

        total_docs = max(1, len(parsed_docs))
        q_set = set(q_tokens)

        best_match: Optional[ExperienceMatch] = None
        best_score = 0.0

        for row, d_tokens in parsed_docs:
            tool_name = str(row["tool_name"])
            if tool_name in _DESTRUCTIVE_TOOLS:
                continue
            d_norm = str(row["normalized_command"])
            if norm == d_norm:
                score = 1.0
            else:
                d_set = set(d_tokens)
                union = q_set | d_set
                if not union:
                    continue
                # IDF-weighted Jaccard
                inter_w = sum(
                    math.log((total_docs + 1) / (doc_freq[t] + 1)) + 1.0
                    for t in (q_set & d_set)
                )
                union_w = sum(
                    math.log((total_docs + 1) / (doc_freq[t] + 1)) + 1.0
                    for t in union
                )
                jaccard_w = inter_w / union_w if union_w > 0 else 0.0
                seq_ratio = SequenceMatcher(None, norm, d_norm).ratio()
                score = 0.65 * jaccard_w + 0.35 * seq_ratio

            if score > best_score:
                best_score = score
                try:
                    args = json.loads(row["tool_args_json"] or "{}")
                except Exception:
                    args = {}
                best_match = ExperienceMatch(
                    episode_id=int(row["id"]),
                    normalized_command=d_norm,
                    tool_name=tool_name,
                    tool_args=args if isinstance(args, dict) else {},
                    score=round(score, 4),
                    source_provider=str(row["execution_source"]),
                )

        if best_match and best_match.score >= min_score:
            return best_match
        return None

    def mark_reused(self, episode_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE episodic_memory
                SET reuse_count = reuse_count + 1, last_reused_at = ?
                WHERE id = ?
                """,
                (_now_iso(), episode_id),
            )

    def recent_failures(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, raw_command, tool_name, error_message, recovery_action, resolved
                FROM failure_memory
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_training_dataset(
        self,
        output_path: Optional[Path] = None,
        *,
        approved_only: bool = True,
    ) -> Path:
        target = output_path or (settings.personalization_dir / "evaluation_dataset.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        query = (
            "SELECT created_at, instruction, intent_json, tool_calls_json, expected_outcome, source_provider "
            "FROM training_dataset "
            + ("WHERE approved = 1 AND verified = 1 " if approved_only else "")
            + "ORDER BY id ASC"
        )
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()

        examples: List[Dict[str, Any]] = []
        for r in rows:
            examples.append(
                {
                    "created_at": r["created_at"],
                    "instruction": _sanitize_text(r["instruction"]),
                    "intent": json.loads(r["intent_json"] or "{}"),
                    "tool_calls": json.loads(r["tool_calls_json"] or "[]"),
                    "expected_outcome": _sanitize_text(r["expected_outcome"] or ""),
                    "source_provider": r["source_provider"],
                }
            )

        target.write_text(
            json.dumps({"count": len(examples), "examples": examples}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target

    def record_profile_fact(
        self,
        *,
        key: str,
        value: str,
        source: str,
        verification_status: str = "explicitly_stated",
        confidence: float = 1.0,
        supersede_existing: bool = False,
    ) -> None:
        safe_val = _sanitize_text(str(value)).strip()
        if not key or not safe_val:
            return
        now = _now_iso()
        with self._connect() as conn:
            if supersede_existing:
                conn.execute(
                    """
                    UPDATE profile_memory_audit
                    SET superseded = 1, superseded_at = ?
                    WHERE fact_key = ? AND superseded = 0 AND fact_value != ?
                    """,
                    (now, key, safe_val),
                )
            existing = conn.execute(
                """
                SELECT id FROM profile_memory_audit
                WHERE fact_key = ? AND fact_value = ? AND superseded = 0
                """,
                (key, safe_val),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO profile_memory_audit (
                        created_at, fact_key, fact_value, confidence, source, verification_status, superseded
                    ) VALUES (?, ?, ?, ?, ?, ?, 0)
                    """,
                    (now, key, safe_val, float(confidence), source, verification_status),
                )

    def get_active_profile_audit(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT fact_key, fact_value, confidence, source, verification_status, created_at
                FROM profile_memory_audit
                WHERE superseded = 0
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_profile_fact(self, key: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM profile_memory_audit WHERE fact_key = ?",
                (key,),
            )
