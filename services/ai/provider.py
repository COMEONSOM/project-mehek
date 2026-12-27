# services/ai/provider.py
"""
Centralized Multi-Provider AI Router: Groq (Level 2) -> Gemini (Level 3).

Oblique AI (Level 1) runs before this manager. All cloud providers share the
same validated CommandRegistry and emit real-time provider_status events.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from google.genai import types
import httpx

from configs.settings import settings
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_provider import GroqConfigError, GroqError, GroqProvider, GroqUnavailableError
from services.ai.llm import (
    GeminiConfigError,
    GeminiConnectionError,
    GeminiError,
    GeminiTurnResult,
    LLMClient,
    Message,
)

logger = logging.getLogger(__name__)

ProviderStatusCallback = Optional[Callable[[str, str, str], None]]


@dataclass
class ProviderTurnResult:
    turn: GeminiTurnResult
    provider_used: str  # "groq" | "gemini" | "none"
    fallback_used: bool = False
    user_error: str = ""
    failed_providers: List[str] | None = None


class GeminiProvider:
    """Level 3 cloud AI fallback provider using Google Gemini."""

    name = "gemini"

    def __init__(self, client: Optional[LLMClient] = None) -> None:
        self.client = client or LLMClient()

    def is_available(self) -> bool:
        return self.client.is_configured()

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> GeminiTurnResult:
        return self.client.generate_with_tools(messages, tools=tools)

    def chat(self, messages: List[Message]) -> str:
        return self.client.chat(messages)


class LocalAIProvider:
    """Optional local Ollama HTTP fallback (preserved for compatibility)."""

    name = "ollama"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model if model is not None else settings.ollama_model
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=1.5)
            return resp.status_code == 200 and bool(resp.json().get("models"))
        except Exception:
            return False

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> GeminiTurnResult:
        return GeminiTurnResult(text=self.chat(messages))

    def chat(self, messages: List[Message]) -> str:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return str(resp.json().get("message", {}).get("content", "")).strip()


class AIProviderManager:
    """
    Coordinates Cloud AI execution strictly in order:
    1. Groq (secondary cloud provider after Oblique AI)
    2. Gemini (third-priority cloud fallback)

    Never exposes raw HTTP/JSON exception dumps in user-facing messages.
    """

    def __init__(
        self,
        *,
        groq: Optional[GroqProvider] = None,
        primary: Optional[GeminiProvider] = None,
        fallback: Optional[LocalAIProvider] = None,
        budget: Optional[UsageBudgetTracker] = None,
        local_fallback_enabled: Optional[bool] = None,
    ) -> None:
        self.groq = groq or GroqProvider()
        self.gemini = primary or GeminiProvider()
        self.fallback = fallback
        self.budget = budget or UsageBudgetTracker()
        self.local_fallback_enabled = bool(local_fallback_enabled)

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
        status_callback: ProviderStatusCallback = None,
        request_id: str = "",
    ) -> ProviderTurnResult:
        failed_providers: List[str] = []

        # ── Step 1: Groq Cloud Provider ───────────────────────────────────────
        groq_allowed, groq_budget_msg = self.budget.can_use_provider("groq")
        if groq_allowed and self.groq.is_available():
            self._emit_status(status_callback, "groq", "running", "Groq is running")
            t0 = time.perf_counter()
            try:
                turn = self.groq.generate_with_tools(messages, tools=tools)
                usage = (
                    turn.model_content.get("usage", {})
                    if isinstance(turn.model_content, dict)
                    else {}
                )
                self.budget.record_request(
                    provider="groq",
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("output_tokens", 0)),
                    total_tokens=int(usage.get("total_tokens", 0)),
                )
                return ProviderTurnResult(
                    turn=turn,
                    provider_used="groq",
                    fallback_used=False,
                    failed_providers=failed_providers,
                )
            except (GroqConfigError, GroqUnavailableError, GroqError) as exc:
                dur_ms = (time.perf_counter() - t0) * 1000.0
                failed_providers.append("groq")
                logger.warning(
                    "Provider failure provider=groq req=%s status=%s category=%s duration_ms=%.1f model=%s detail=%s",
                    request_id or "none",
                    getattr(exc, "status_code", None),
                    getattr(exc, "category", "error"),
                    dur_ms,
                    self.groq.model,
                    exc,
                )
                self._emit_status(
                    status_callback,
                    "groq",
                    "unavailable",
                    "Groq is unavailable. Switching to Gemini...",
                )
        else:
            reason = groq_budget_msg or "Groq API key not configured"
            failed_providers.append("groq")
            logger.info("Skipping Groq (%s); switching to Gemini.", reason)
            self._emit_status(
                status_callback,
                "groq",
                "unavailable",
                "Groq is unavailable. Switching to Gemini...",
            )

        # ── Step 2: Google Gemini Fallback ────────────────────────────────────
        gem_allowed, gem_budget_msg = self.budget.can_use_provider("gemini")
        if gem_allowed and self.gemini.is_available():
            self._emit_status(status_callback, "gemini", "running", "Gemini is running")
            t0 = time.perf_counter()
            try:
                turn = self.gemini.generate_with_tools(messages, tools=tools)
                self.budget.record_request(provider="gemini")
                return ProviderTurnResult(
                    turn=turn,
                    provider_used="gemini",
                    fallback_used=True,
                    failed_providers=failed_providers,
                )
            except (GeminiConfigError, GeminiConnectionError, GeminiError) as exc:
                dur_ms = (time.perf_counter() - t0) * 1000.0
                failed_providers.append("gemini")
                logger.error(
                    "Provider failure provider=gemini req=%s duration_ms=%.1f model=%s detail=%s",
                    request_id or "none",
                    dur_ms,
                    settings.gemini_model,
                    exc,
                )
                self._emit_status(
                    status_callback,
                    "gemini",
                    "unavailable",
                    "Gemini is not responding right now. Please try again shortly.",
                )
        else:
            failed_providers.append("gemini")
            logger.warning("Gemini unavailable: %s", gem_budget_msg or "API key not configured")

        # ── Optional Local Fallback (when explicitly passed & enabled) ────────
        if self.local_fallback_enabled and self.fallback is not None and self.fallback.is_available():
            try:
                turn = self.fallback.generate_with_tools(messages, tools=tools)
                return ProviderTurnResult(
                    turn=turn,
                    provider_used=self.fallback.name,
                    fallback_used=True,
                    failed_providers=failed_providers,
                )
            except Exception as exc:
                logger.warning("Local fallback failed: %s", exc)

        # ── Both Providers Unavailable ────────────────────────────────────────
        if failed_providers == ["gemini"]:
            user_msg = "Gemini is not responding right now. Please try again shortly."
        else:
            user_msg = (
                "Cloud AI services are temporarily unavailable. "
                "Please try again later. Your command was not executed."
            )

        return ProviderTurnResult(
            turn=GeminiTurnResult(),
            provider_used="none",
            fallback_used=True,
            user_error=user_msg,
            failed_providers=failed_providers,
        )

    @staticmethod
    def _emit_status(
        cb: ProviderStatusCallback,
        provider: str,
        state: str,
        message: str,
    ) -> None:
        if cb:
            cb(provider, state, message)
