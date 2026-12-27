# services/ai/budget.py
"""
Zero-Cost Usage Protection & Daily API Budget Tracker.

Tracks daily request counts and token usage for both Groq and Gemini,
enforces configurable daily request limits, and never initiates paid upgrades.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from configs.settings import settings


@dataclass
class DailyUsage:
    date: str
    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    blocked_requests: int = 0


class UsageBudgetTracker:
    """Persists daily cloud AI request & token counters per provider."""

    def __init__(
        self,
        storage_path: Optional[str | Path] = None,
        *,
        daily_request_limit: Optional[int] = None,
        gemini_enabled: Optional[bool] = None,
        free_tier_only: Optional[bool] = None,
        groq_daily_limit: Optional[int] = None,
        groq_enabled: Optional[bool] = None,
    ) -> None:
        self.storage_path = Path(storage_path) if storage_path else settings.usage_budget_path
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.daily_request_limit = (
            daily_request_limit
            if daily_request_limit is not None
            else settings.gemini_daily_request_limit
        )
        self.gemini_enabled = (
            gemini_enabled if gemini_enabled is not None else settings.gemini_enabled
        )
        self.free_tier_only = (
            free_tier_only if free_tier_only is not None else settings.gemini_free_tier_only
        )
        self.groq_daily_limit = (
            groq_daily_limit
            if groq_daily_limit is not None
            else settings.groq_daily_request_limit
        )
        self.groq_enabled = (
            groq_enabled if groq_enabled is not None else settings.groq_enabled
        )

    def can_use_provider(self, provider: str) -> tuple[bool, str]:
        prov = (provider or "gemini").strip().lower()
        if prov == "groq":
            if not self.groq_enabled:
                return False, "Groq requests are disabled (GROQ_ENABLED=false)."
            usage = self.get_today_usage(provider="groq")
            if usage.requests >= self.groq_daily_limit:
                self.record_blocked(provider="groq")
                return (
                    False,
                    f"Daily Groq request budget reached ({usage.requests}/{self.groq_daily_limit}).",
                )
            return True, ""

        if not self.gemini_enabled:
            return False, "Gemini cloud requests are disabled (GEMINI_ENABLED=false)."
        usage = self.get_today_usage(provider="gemini")
        if usage.requests >= self.daily_request_limit:
            self.record_blocked(provider="gemini")
            return (
                False,
                f"Daily Gemini request budget reached ({usage.requests}/{self.daily_request_limit}).",
            )
        return True, ""

    def can_use_gemini(self) -> tuple[bool, str]:
        return self.can_use_provider("gemini")

    def can_use_groq(self) -> tuple[bool, str]:
        return self.can_use_provider("groq")

    def record_request(
        self,
        *,
        provider: str = "gemini",
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> DailyUsage:
        data = self._load_all()
        key = self._bucket_key(provider)
        today = self._today()
        entry = DailyUsage(**data.get(key, {"date": today}))
        entry.requests += 1
        entry.prompt_tokens += max(0, int(prompt_tokens))
        entry.output_tokens += max(0, int(output_tokens))
        entry.total_tokens += max(0, int(total_tokens or (prompt_tokens + output_tokens)))
        data[key] = asdict(entry)
        self._save_all(data)
        return entry

    def record_blocked(self, *, provider: str = "gemini") -> None:
        data = self._load_all()
        key = self._bucket_key(provider)
        today = self._today()
        entry = DailyUsage(**data.get(key, {"date": today}))
        entry.blocked_requests += 1
        data[key] = asdict(entry)
        self._save_all(data)

    def get_today_usage(self, *, provider: str = "gemini") -> DailyUsage:
        data = self._load_all()
        today = self._today()
        raw = data.get(self._bucket_key(provider))
        if isinstance(raw, dict):
            return DailyUsage(**raw)
        # Backward compatibility with legacy date-only Gemini key
        if provider == "gemini" and isinstance(data.get(today), dict):
            return DailyUsage(**data[today])
        return DailyUsage(date=today)

    def get_summary(self) -> Dict[str, Any]:
        gem = self.get_today_usage(provider="gemini")
        grq = self.get_today_usage(provider="groq")
        return {
            "date": gem.date,
            "gemini": {
                "requests": gem.requests,
                "daily_limit": self.daily_request_limit,
                "remaining_requests": max(0, self.daily_request_limit - gem.requests),
                "total_tokens": gem.total_tokens,
                "blocked_requests": gem.blocked_requests,
                "enabled": self.gemini_enabled,
            },
            "groq": {
                "requests": grq.requests,
                "daily_limit": self.groq_daily_limit,
                "remaining_requests": max(0, self.groq_daily_limit - grq.requests),
                "total_tokens": grq.total_tokens,
                "blocked_requests": grq.blocked_requests,
                "enabled": self.groq_enabled,
            },
            "requests": gem.requests,
            "daily_limit": self.daily_request_limit,
            "remaining_requests": max(0, self.daily_request_limit - gem.requests),
            "free_tier_only": self.free_tier_only,
            "gemini_enabled": self.gemini_enabled,
        }

    def _load_all(self) -> Dict[str, Any]:
        if not self.storage_path.exists():
            return {}
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_all(self, data: Dict[str, Any]) -> None:
        self.storage_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def _bucket_key(cls, provider: str) -> str:
        return f"{cls._today()}:{provider.strip().lower()}"

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")
