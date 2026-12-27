# services/ai/provider.py
"""
Extensible AI Provider Architecture (Level 2 Primary + Level 3 Optional Local Fallback).

All providers share the same validated CommandRegistry and execution layer.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

import httpx
from google.genai import types

from configs.settings import settings
from services.ai.budget import UsageBudgetTracker
from services.ai.llm import (
    GeminiConfigError,
    GeminiConnectionError,
    GeminiError,
    GeminiTurnResult,
    LLMClient,
    Message,
    ToolCall,
)

logger = logging.getLogger(__name__)


@dataclass
class ProviderTurnResult:
    turn: GeminiTurnResult
    provider_used: str  # "gemini" | "ollama" | "none"
    fallback_used: bool = False
    error: str = ""


class AIProvider(Protocol):
    name: str

    def is_available(self) -> bool:
        ...

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> GeminiTurnResult:
        ...

    def chat(self, messages: List[Message]) -> str:
        ...


class GeminiProvider:
    """Level 2 primary cloud AI provider using Google Gemini."""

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
    """
    Level 3 optional local AI fallback (Ollama HTTP adapter).

    Never auto-installs or downloads models, never runs for routine commands,
    and only activates when explicitly enabled and an installed model is found.
    """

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
            if resp.status_code != 200:
                return False
            models = resp.json().get("models", [])
            if not models:
                return False
            if self.model:
                return any(
                    str(m.get("name", "")).startswith(self.model) for m in models
                )
            return True
        except Exception:
            return False

    def _resolve_model(self) -> Optional[str]:
        if self.model:
            return self.model
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=1.5)
            models = resp.json().get("models", [])
            if models:
                return str(models[0].get("name", ""))
        except Exception:
            pass
        return None

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> GeminiTurnResult:
        target_model = self._resolve_model()
        if not target_model:
            raise RuntimeError("No local Ollama model is available.")

        tool_names = []
        if tools:
            for t in tools:
                for decl in getattr(t, "function_declarations", []) or []:
                    tool_names.append(f"{decl.name}: {decl.description}")

        sys_hint = (
            "You are a local fallback assistant. If a registered tool is clearly needed, "
            "respond with JSON {\"tool\": \"<name>\", \"arguments\": {...}}; otherwise answer concisely.\n"
            "Available tools:\n" + "\n".join(tool_names[:20])
        )
        ollama_msgs = [{"role": "system", "content": sys_hint}] + list(messages)

        start = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": target_model, "messages": ollama_msgs, "stream": False},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        content = str(resp.json().get("message", {}).get("content", "")).strip()
        latency_ms = (time.perf_counter() - start) * 1000.0

        calls: List[ToolCall] = []
        if content.startswith("{") and '"tool"' in content:
            try:
                parsed = json.loads(content)
                tool_name = str(parsed.get("tool", "")).strip()
                if tool_name:
                    calls.append(
                        ToolCall(
                            name=tool_name,
                            args=parsed.get("arguments", {}) if isinstance(parsed.get("arguments"), dict) else {},
                        )
                    )
                    content = ""
            except Exception:
                pass

        return GeminiTurnResult(
            text=content,
            function_calls=calls,
            latency_ms=latency_ms,
            model=target_model,
        )

    def chat(self, messages: List[Message]) -> str:
        target_model = self._resolve_model()
        if not target_model:
            raise RuntimeError("No local Ollama model is available.")
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": target_model, "messages": messages, "stream": False},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return str(resp.json().get("message", {}).get("content", "")).strip()


class AIProviderManager:
    """
    Coordinates Level 2 (Gemini Cloud) and Level 3 (Optional Local AI Fallback)
    with Zero-Cost Usage Protection.
    """

    def __init__(
        self,
        *,
        primary: Optional[GeminiProvider] = None,
        fallback: Optional[LocalAIProvider] = None,
        budget: Optional[UsageBudgetTracker] = None,
        local_fallback_enabled: Optional[bool] = None,
    ) -> None:
        self.primary = primary or GeminiProvider()
        self.fallback = fallback or LocalAIProvider()
        self.budget = budget or UsageBudgetTracker()
        self.local_fallback_enabled = (
            local_fallback_enabled
            if local_fallback_enabled is not None
            else settings.local_fallback_enabled
        )

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> ProviderTurnResult:
        allowed, budget_reason = self.budget.can_use_gemini()
        primary_error = budget_reason

        if allowed:
            try:
                turn = self.primary.generate_with_tools(messages, tools=tools)
                self.budget.record_request()
                return ProviderTurnResult(turn=turn, provider_used="gemini", fallback_used=False)
            except (GeminiConfigError, GeminiConnectionError, GeminiError) as exc:
                primary_error = str(exc)
                logger.warning("Gemini primary failed (%s); checking fallback.", primary_error)

        if self.local_fallback_enabled and self.fallback.is_available():
            try:
                turn = self.fallback.generate_with_tools(messages, tools=tools)
                return ProviderTurnResult(
                    turn=turn,
                    provider_used=self.fallback.name,
                    fallback_used=True,
                    error=primary_error,
                )
            except Exception as exc:
                logger.warning("Local fallback failed: %s", exc)
                return ProviderTurnResult(
                    turn=GeminiTurnResult(),
                    provider_used="none",
                    fallback_used=True,
                    error=f"{primary_error} Local fallback also failed: {exc}",
                )

        return ProviderTurnResult(
            turn=GeminiTurnResult(),
            provider_used="none",
            fallback_used=False,
            error=primary_error or "No AI provider is currently available.",
        )

    def chat(self, messages: List[Message]) -> tuple[str, str]:
        allowed, reason = self.budget.can_use_gemini()
        if allowed:
            try:
                reply = self.primary.chat(messages)
                self.budget.record_request()
                return reply, "gemini"
            except GeminiError as exc:
                reason = str(exc)

        if self.local_fallback_enabled and self.fallback.is_available():
            return self.fallback.chat(messages), self.fallback.name

        raise GeminiError(reason or "No AI provider available.")
