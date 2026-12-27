# services/ai/budget.py
"""
Zero-Cost Usage Protection & Daily API Budget Tracker.

Tracks Gemini API request counts and token usage per day, enforces a
configurable daily request limit, and never initiates paid upgrades.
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
    """Persists daily cloud AI request & token counters."""

    def __init__(
        self,
        storage_path: Optional[str | Path] = None,
        *,
        daily_request_limit: Optional[int] = None,
        gemini_enabled: Optional[bool] = None,
        free_tier_only: Optional[bool] = None,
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

    def can_use_gemini(self) -> tuple[bool, str]:
        if not self.gemini_enabled:
            return False, "Gemini cloud requests are disabled (GEMINI_ENABLED=false)."
        usage = self.get_today_usage()
        if usage.requests >= self.daily_request_limit:
            self.record_blocked()
            return (
                False,
                f"Daily Gemini request budget reached ({usage.requests}/{self.daily_request_limit}).",
            )
        return True, ""

    def record_request(
        self,
        *,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
    ) -> DailyUsage:
        data = self._load_all()
        today = self._today()
        entry = DailyUsage(**data.get(today, {"date": today}))
        entry.requests += 1
        entry.prompt_tokens += max(0, int(prompt_tokens))
        entry.output_tokens += max(0, int(output_tokens))
        entry.total_tokens += max(0, int(total_tokens or (prompt_tokens + output_tokens)))
        data[today] = asdict(entry)
        self._save_all(data)
        return entry

    def record_blocked(self) -> None:
        data = self._load_all()
        today = self._today()
        entry = DailyUsage(**data.get(today, {"date": today}))
        entry.blocked_requests += 1
        data[today] = asdict(entry)
        self._save_all(data)

    def get_today_usage(self) -> DailyUsage:
        data = self._load_all()
        today = self._today()
        raw = data.get(today)
        if isinstance(raw, dict):
            return DailyUsage(**raw)
        return DailyUsage(date=today)

    def get_summary(self) -> Dict[str, Any]:
        usage = self.get_today_usage()
        return {
            "date": usage.date,
            "requests": usage.requests,
            "daily_limit": self.daily_request_limit,
            "remaining_requests": max(0, self.daily_request_limit - usage.requests),
            "prompt_tokens": usage.prompt_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
            "blocked_requests": usage.blocked_requests,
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

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")
