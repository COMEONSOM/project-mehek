# services/ai/groq_model_manager.py
"""
Groq Multi-Model Intelligence Pool Manager.

Manages dynamic model discovery (GET /openai/v1/models), capability registry,
task-based model selection, per-model rate-limit header parsing, soft quota
enforcement, automatic cooldowns, and persistent SQLite usage tracking.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import httpx

from configs.settings import settings

logger = logging.getLogger(__name__)

_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_COMPLEX_KEYWORDS_RE = re.compile(
    r"\b(architect|architecture|plan|multi[- ]step|workflow|analyze|analysis|debug|refactor|"
    r"compare|algorithm|explain\s+in\s+detail|step[- ]by[- ]step|script|python|code)\b",
    re.IGNORECASE,
)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)", re.IGNORECASE)


def parse_reset_seconds(value: Optional[str], default: float = 60.0) -> float:
    """Parse Groq rate-limit reset strings ('6s', '1m30s', '250ms', '12') into seconds."""
    if not value:
        return default
    raw = str(value).strip()
    if not raw:
        return default
    try:
        return max(1.0, float(raw))
    except ValueError:
        pass
    total = 0.0
    for num_s, unit in _DURATION_PART_RE.findall(raw):
        num = float(num_s)
        u = unit.lower()
        if u == "ms":
            total += num / 1000.0
        elif u == "s":
            total += num
        elif u == "m":
            total += num * 60.0
        elif u == "h":
            total += num * 3600.0
    return max(1.0, total) if total > 0 else default


def friendly_model_name(model_id: str) -> str:
    low = (model_id or "").lower()
    if "gpt-oss-20b" in low:
        return "GPT-OSS 20B"
    if "gpt-oss-120b" in low:
        return "GPT-OSS 120B"
    if "qwen3.8-27b" in low or "qwen" in low:
        return "Qwen 3.8 27B"
    if "prompt-guard" in low:
        return "Llama Prompt Guard 2 86M"
    return model_id


@dataclass
class ModelCapabilities:
    model_id: str
    provider: str = "groq"
    available: bool = True
    tool_calling: bool = True
    json_mode: bool = True
    reasoning: bool = True
    multilingual: bool = True
    vision: bool = False
    security_classification: bool = False
    free_tier_eligible: bool = True
    supported_operations: List[str] = field(
        default_factory=lambda: ["general_reasoning", "tool_selection", "task_planning"]
    )
    rpm_limit: int = 10
    rpd_limit: int = 100
    tpm_limit: int = 8000
    tpd_limit: int = 200000


_DEFAULT_REGISTRY: Dict[str, ModelCapabilities] = {
    "openai/gpt-oss-20b": ModelCapabilities(
        model_id="openai/gpt-oss-20b",
        supported_operations=["general_reasoning", "tool_selection", "task_planning"],
    ),
    "qwen/qwen3.8-27b": ModelCapabilities(
        model_id="qwen/qwen3.8-27b",
        multilingual=True,
        supported_operations=["multilingual", "structured_reasoning", "coding", "tool_selection"],
    ),
    "openai/gpt-oss-120b": ModelCapabilities(
        model_id="openai/gpt-oss-120b",
        supported_operations=["complex_reasoning", "task_planning", "tool_selection", "general_reasoning"],
    ),
    "meta-llama/llama-prompt-guard-2-86m": ModelCapabilities(
        model_id="meta-llama/llama-prompt-guard-2-86m",
        tool_calling=False,
        json_mode=False,
        reasoning=False,
        multilingual=False,
        security_classification=True,
        supported_operations=["security_classification"],
        tpm_limit=15000,
        tpd_limit=500000,
    ),
}


class GroqModelManager:
    """Centralized capability-aware & quota-aware Groq model pool manager."""

    MODELS_ENDPOINT = "https://api.groq.com/openai/v1/models"
    DISCOVERY_TTL_SECONDS = 6 * 3600

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        db_path: Optional[Path] = None,
        cache_path: Optional[Path] = None,
        chat_models: Optional[Sequence[str]] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        self.db_path = Path(db_path) if db_path else settings.behaviour_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path = cache_path or (
            settings.personalization_dir / "groq_models_cache.json"
        )
        self.chat_models: List[str] = list(chat_models or settings.groq_chat_models)
        self.registry: Dict[str, ModelCapabilities] = {}
        self._rpm_timestamps: Dict[str, List[float]] = {}
        self._last_switch_event: str = ""
        self._active_model: str = ""
        self._init_db()
        self._init_registry()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_quota_state (
                    model_id TEXT PRIMARY KEY,
                    date_utc TEXT NOT NULL,
                    rpd_count INTEGER NOT NULL DEFAULT 0,
                    tpd_estimated INTEGER NOT NULL DEFAULT 0,
                    remaining_requests INTEGER,
                    remaining_tokens INTEGER,
                    reset_requests_at REAL,
                    cooldown_until REAL,
                    last_error_code INTEGER,
                    last_error_reason TEXT,
                    success_count INTEGER NOT NULL DEFAULT 0,
                    failure_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    request_time TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    remaining_quota INTEGER,
                    rate_limit_reset TEXT,
                    fallback_reason TEXT,
                    task_id TEXT,
                    execution_source TEXT
                );
                """
            )

    def _init_registry(self) -> None:
        for mid, caps in _DEFAULT_REGISTRY.items():
            self.registry[mid] = ModelCapabilities(**asdict(caps))
        for mid in self.chat_models:
            if mid not in self.registry:
                self.registry[mid] = ModelCapabilities(model_id=mid)
        self._load_cached_discovery()

    def _load_cached_discovery(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            discovered_ids = set(data.get("model_ids") or [])
            if not discovered_ids:
                return
            for mid, caps in self.registry.items():
                caps.available = mid in discovered_ids
            for mid in discovered_ids:
                if mid not in self.registry and "prompt-guard" not in mid.lower():
                    self.registry[mid] = ModelCapabilities(model_id=mid, available=True)
        except Exception:
            pass

    def discover_models(self, *, force: bool = False) -> Dict[str, Any]:
        """Query GET https://api.groq.com/openai/v1/models and update availability."""
        from services.ai.operating_mode import get_operating_mode_manager

        if not get_operating_mode_manager().is_provider_allowed("groq"):
            return {"discovered": False, "reason": "blocked_by_private_mode"}
        if not self.api_key or not settings.groq_enable_model_discovery:
            return {"discovered": False, "reason": "disabled_or_missing_key"}

        if not force and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                ts = float(cached.get("fetched_at", 0.0))
                if (time.time() - ts) < self.DISCOVERY_TTL_SECONDS:
                    return {"discovered": True, "cached": True, "model_ids": cached.get("model_ids", [])}
            except Exception:
                pass

        try:
            resp = httpx.get(
                self.MODELS_ENDPOINT,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10.0,
            )
            if resp.status_code != 200:
                return {"discovered": False, "status_code": resp.status_code}
            payload = resp.json()
            items = payload.get("data", []) if isinstance(payload, dict) else []
            discovered_ids = {str(item.get("id", "")).strip() for item in items if item.get("id")}
            for mid, caps in self.registry.items():
                caps.available = mid in discovered_ids
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(
                    {
                        "fetched_at": time.time(),
                        "model_ids": sorted(discovered_ids),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return {"discovered": True, "cached": False, "model_ids": sorted(discovered_ids)}
        except Exception as exc:
            logger.debug("Groq model discovery failed: %s", exc)
            return {"discovered": False, "reason": str(exc)}

    @staticmethod
    def classify_task(messages: Sequence[Dict[str, str]]) -> str:
        """Classify task into 'multilingual' | 'complex' | 'general'."""
        user_text = " ".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "user"
        ).strip()
        if not user_text:
            return "general"
        if _BENGALI_RE.search(user_text):
            return "multilingual"
        if len(user_text.split()) >= 18 or _COMPLEX_KEYWORDS_RE.search(user_text):
            return "complex"
        return "general"

    def _today_utc(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _get_quota_row(self, model_id: str) -> Dict[str, Any]:
        today = self._today_utc()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_quota_state WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            if row is None:
                return {
                    "model_id": model_id,
                    "date_utc": today,
                    "rpd_count": 0,
                    "tpd_estimated": 0,
                    "remaining_requests": None,
                    "remaining_tokens": None,
                    "reset_requests_at": None,
                    "cooldown_until": None,
                    "last_error_code": None,
                    "last_error_reason": "",
                    "success_count": 0,
                    "failure_count": 0,
                }
            d = dict(row)
            if d["date_utc"] != today:
                d["date_utc"] = today
                d["rpd_count"] = 0
                d["tpd_estimated"] = 0
                d["remaining_requests"] = None
            return d

    def _recent_rpm(self, model_id: str) -> int:
        now = time.time()
        stamps = [t for t in self._rpm_timestamps.get(model_id, []) if now - t < 60.0]
        self._rpm_timestamps[model_id] = stamps
        return len(stamps)

    def is_model_eligible(self, model_id: str) -> tuple[bool, str]:
        caps = self.registry.get(model_id)
        if caps is None:
            return False, "unregistered"
        if caps.security_classification or not caps.tool_calling:
            return False, "non_generative_model"
        if not caps.available:
            return False, "unavailable"

        row = self._get_quota_row(model_id)
        now = time.time()
        if row.get("cooldown_until") and float(row["cooldown_until"]) > now:
            return False, "cooldown"

        if settings.groq_enable_quota_aware_routing:
            if self._recent_rpm(model_id) >= settings.groq_per_model_rpm_soft_limit:
                return False, "rpm_soft_limit"
            if int(row.get("rpd_count", 0)) >= settings.groq_per_model_rpd_soft_limit:
                return False, "rpd_soft_limit"
            rem_req = row.get("remaining_requests")
            if rem_req is not None and int(rem_req) <= 0:
                reset_at = float(row.get("reset_requests_at") or 0.0)
                if reset_at > now:
                    return False, "server_quota_exhausted"

        return True, ""

    def select_candidate_models(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        exclude: Optional[Set[str]] = None,
    ) -> List[str]:
        """Return ordered eligible generative models for this task."""
        excluded = exclude or set()
        task_cat = self.classify_task(messages)

        preferred_map = {
            "general": settings.groq_model_general,
            "multilingual": settings.groq_model_multilingual,
            "complex": settings.groq_model_complex,
        }
        preferred = preferred_map.get(task_cat, settings.groq_model_general)

        ordered_pool: List[str] = []
        if preferred in self.chat_models or preferred in self.registry:
            ordered_pool.append(preferred)
        for m in self.chat_models:
            if m not in ordered_pool:
                ordered_pool.append(m)

        if not settings.groq_enable_multi_model_routing:
            ordered_pool = ordered_pool[:1]

        eligible: List[str] = []
        for mid in ordered_pool:
            if mid in excluded:
                continue
            ok, _ = self.is_model_eligible(mid)
            if ok:
                eligible.append(mid)
        return eligible

    def parse_rate_limit_headers(self, headers: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not headers:
            return {}
        lowered = {str(k).lower(): v for k, v in headers.items()}
        parsed: Dict[str, Any] = {}
        for hdr, key in (
            ("x-ratelimit-limit-requests", "limit_requests"),
            ("x-ratelimit-limit-tokens", "limit_tokens"),
            ("x-ratelimit-remaining-requests", "remaining_requests"),
            ("x-ratelimit-remaining-tokens", "remaining_tokens"),
        ):
            if hdr in lowered:
                try:
                    parsed[key] = int(lowered[hdr])
                except (TypeError, ValueError):
                    pass
        if "x-ratelimit-reset-requests" in lowered:
            parsed["reset_requests_raw"] = str(lowered["x-ratelimit-reset-requests"])
            parsed["reset_requests_at"] = time.time() + parse_reset_seconds(
                parsed["reset_requests_raw"], 60.0
            )
        if "x-ratelimit-reset-tokens" in lowered:
            parsed["reset_tokens_raw"] = str(lowered["x-ratelimit-reset-tokens"])
        if "retry-after" in lowered:
            parsed["retry_after_s"] = parse_reset_seconds(str(lowered["retry-after"]), 60.0)
        return parsed

    def record_success(
        self,
        *,
        model_id: str,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
        headers: Optional[Dict[str, Any]] = None,
        task_id: str = "",
        execution_source: str = "groq",
    ) -> None:
        self._active_model = model_id
        now = time.time()
        self._rpm_timestamps.setdefault(model_id, []).append(now)

        hdrs = self.parse_rate_limit_headers(headers)
        row = self._get_quota_row(model_id)
        today = self._today_utc()
        tot = int(total_tokens or (prompt_tokens + output_tokens))

        rpd = int(row["rpd_count"]) + 1
        tpd = int(row["tpd_estimated"]) + tot
        rem_req = hdrs.get("remaining_requests", row.get("remaining_requests"))
        rem_tok = hdrs.get("remaining_tokens", row.get("remaining_tokens"))
        reset_at = hdrs.get("reset_requests_at", row.get("reset_requests_at"))
        succ = int(row["success_count"]) + 1
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_quota_state (
                    model_id, date_utc, rpd_count, tpd_estimated, remaining_requests,
                    remaining_tokens, reset_requests_at, cooldown_until, last_error_code,
                    last_error_reason, success_count, failure_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, '', ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    date_utc = excluded.date_utc,
                    rpd_count = excluded.rpd_count,
                    tpd_estimated = excluded.tpd_estimated,
                    remaining_requests = excluded.remaining_requests,
                    remaining_tokens = excluded.remaining_tokens,
                    reset_requests_at = excluded.reset_requests_at,
                    cooldown_until = NULL,
                    success_count = excluded.success_count,
                    updated_at = excluded.updated_at
                """,
                (model_id, today, rpd, tpd, rem_req, rem_tok, reset_at, succ, int(row["failure_count"]), now_iso),
            )
            conn.execute(
                """
                INSERT INTO model_usage_log (
                    model_id, provider, request_time, outcome, input_tokens, output_tokens,
                    total_tokens, remaining_quota, rate_limit_reset, fallback_reason,
                    task_id, execution_source
                ) VALUES (?, 'groq', ?, 'success', ?, ?, ?, ?, ?, '', ?, ?)
                """,
                (
                    model_id,
                    now_iso,
                    int(prompt_tokens),
                    int(output_tokens),
                    tot,
                    rem_req,
                    str(hdrs.get("reset_requests_raw") or ""),
                    task_id,
                    execution_source,
                ),
            )

    def record_failure(
        self,
        *,
        model_id: str,
        status_code: Optional[int],
        reason: str,
        headers: Optional[Dict[str, Any]] = None,
        task_id: str = "",
    ) -> None:
        hdrs = self.parse_rate_limit_headers(headers)
        row = self._get_quota_row(model_id)
        today = self._today_utc()
        now = time.time()
        now_iso = datetime.now(timezone.utc).isoformat()

        cooldown_until = row.get("cooldown_until")
        if status_code == 429:
            wait_s = hdrs.get("retry_after_s") or parse_reset_seconds(
                hdrs.get("reset_requests_raw"), 60.0
            )
            cooldown_until = now + float(wait_s)
        elif status_code in {500, 502, 503, 504}:
            cooldown_until = now + 20.0
        elif status_code == 404:
            if model_id in self.registry:
                self.registry[model_id].available = False

        fail = int(row["failure_count"]) + 1
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_quota_state (
                    model_id, date_utc, rpd_count, tpd_estimated, remaining_requests,
                    remaining_tokens, reset_requests_at, cooldown_until, last_error_code,
                    last_error_reason, success_count, failure_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    date_utc = excluded.date_utc,
                    cooldown_until = excluded.cooldown_until,
                    last_error_code = excluded.last_error_code,
                    last_error_reason = excluded.last_error_reason,
                    failure_count = excluded.failure_count,
                    updated_at = excluded.updated_at
                """,
                (
                    model_id,
                    today,
                    int(row["rpd_count"]),
                    int(row["tpd_estimated"]),
                    hdrs.get("remaining_requests", row.get("remaining_requests")),
                    hdrs.get("remaining_tokens", row.get("remaining_tokens")),
                    hdrs.get("reset_requests_at", row.get("reset_requests_at")),
                    cooldown_until,
                    status_code,
                    reason[:200],
                    int(row["success_count"]),
                    fail,
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO model_usage_log (
                    model_id, provider, request_time, outcome, input_tokens, output_tokens,
                    total_tokens, remaining_quota, rate_limit_reset, fallback_reason,
                    task_id, execution_source
                ) VALUES (?, 'groq', ?, 'failed', 0, 0, 0, ?, ?, ?, ?, 'groq')
                """,
                (
                    model_id,
                    now_iso,
                    hdrs.get("remaining_requests"),
                    str(hdrs.get("reset_requests_raw") or ""),
                    reason[:200],
                    task_id,
                ),
            )

    def note_switch(self, message: str) -> None:
        self._last_switch_event = message

    def get_pool_status(self) -> Dict[str, Any]:
        models_info: List[Dict[str, Any]] = []
        available_models: List[str] = []
        unavailable_models: List[str] = []
        now = time.time()

        for mid in self.chat_models:
            caps = self.registry.get(mid)
            row = self._get_quota_row(mid)
            ok, block_reason = self.is_model_eligible(mid)
            cd_rem = 0
            if row.get("cooldown_until") and float(row["cooldown_until"]) > now:
                cd_rem = int(round(float(row["cooldown_until"]) - now))
            if ok:
                available_models.append(mid)
            else:
                unavailable_models.append(mid)

            rpd_used = int(row.get("rpd_count", 0))
            soft_rpd = settings.groq_per_model_rpd_soft_limit
            rem_req = row.get("remaining_requests")
            if rem_req is None:
                rem_req = max(0, soft_rpd - rpd_used)

            models_info.append(
                {
                    "model_id": mid,
                    "display_name": friendly_model_name(mid),
                    "eligible": ok,
                    "block_reason": block_reason,
                    "rpm_used": self._recent_rpm(mid),
                    "rpd_used": rpd_used,
                    "rpd_soft_limit": soft_rpd,
                    "remaining_requests": int(rem_req),
                    "tokens_used_estimated": int(row.get("tpd_estimated", 0)),
                    "cooldown_seconds": cd_rem,
                    "last_error_code": row.get("last_error_code"),
                    "last_error_reason": row.get("last_error_reason") or "",
                    "supported_operations": caps.supported_operations if caps else [],
                }
            )

        return {
            "active_model": self._active_model or (available_models[0] if available_models else ""),
            "available_models": available_models,
            "unavailable_models": unavailable_models,
            "last_switch_event": self._last_switch_event,
            "models": models_info,
        }
