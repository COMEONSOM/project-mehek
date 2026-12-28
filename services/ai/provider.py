# services/ai/provider.py
"""
Centralized Multi-Provider AI Router: Groq (Level 2) -> Gemini (Level 3).

Oblique AI (Level 1) runs before this manager. All cloud providers share the
same validated CommandRegistry and emit real-time provider_status events.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from google.genai import types
import httpx

from configs.settings import settings
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_model_manager import GroqModelManager, friendly_model_name
from services.ai.groq_provider import GroqConfigError, GroqError, GroqProvider, GroqUnavailableError
from services.ai.operating_mode import OperatingModeManager, get_operating_mode_manager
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
    """Local Ollama + Qwen provider for Private Mode and Adaptive Mode fallback."""

    name = "ollama"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.configured_model = (model if model is not None else settings.ollama_model).strip()
        self.model = self.configured_model
        self.timeout_seconds = timeout_seconds

    def _fetch_installed_models(self) -> List[str]:
        resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
        if resp.status_code != 200:
            return []
        return [
            str(m.get("name", "")).strip()
            for m in (resp.json().get("models") or [])
            if m.get("name")
        ]

    def _resolve_model(self) -> str:
        if self.model:
            return self.model
        installed = self._fetch_installed_models()
        if not installed:
            return ""
        # Prefer installed Qwen model (e.g. qwen3:8b, qwen3.5:2b)
        qwen = [m for m in installed if "qwen" in m.lower()]
        self.model = qwen[0] if qwen else installed[0]
        return self.model

    def inspect_status(self) -> Dict[str, Any]:
        installed_bin = shutil.which("ollama") is not None
        installed_models: List[str] = []
        service_running = False
        try:
            installed_models = self._fetch_installed_models()
            service_running = True
        except Exception:
            service_running = False

        selected = self.configured_model or (
            next((m for m in installed_models if "qwen" in m.lower()), installed_models[0] if installed_models else "")
        )
        qwen_available = any("qwen" in m.lower() for m in installed_models)
        return {
            "ollama_installed": installed_bin or service_running,
            "service_running": service_running,
            "base_url": self.base_url,
            "installed_models": installed_models,
            "selected_model": selected,
            "qwen_available": qwen_available,
        }

    def is_available(self) -> bool:
        try:
            return bool(self._resolve_model())
        except Exception:
            return False

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> GeminiTurnResult:
        target_model = self._resolve_model()
        if not target_model:
            raise RuntimeError("No local Ollama model is available.")

        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
        }
        ollama_tools = GroqProvider._convert_tools(tools) if tools else []
        if ollama_tools:
            payload["tools"] = ollama_tools

        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}
        content = str(msg.get("content") or "").strip()
        calls: List[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except Exception:
                    raw_args = {}
            calls.append(ToolCall(name=name, args=dict(raw_args) if isinstance(raw_args, dict) else {}))

        return GeminiTurnResult(
            text="" if calls else content,
            function_calls=calls,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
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
        model_manager: Optional[GroqModelManager] = None,
        mode_manager: Optional[OperatingModeManager] = None,
        local_fallback_enabled: Optional[bool] = None,
    ) -> None:
        self.groq = groq or GroqProvider()
        self.gemini = primary or GeminiProvider()
        self.fallback = fallback if fallback is not None else (LocalAIProvider() if settings.ollama_enabled else None)
        self.budget = budget or UsageBudgetTracker()
        self.model_manager = model_manager or GroqModelManager()
        self.mode_manager = mode_manager or get_operating_mode_manager()
        self.local_fallback_enabled = (
            bool(local_fallback_enabled)
            if local_fallback_enabled is not None
            else bool(settings.local_fallback_enabled and settings.ollama_enabled)
        )

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
        status_callback: ProviderStatusCallback = None,
        request_id: str = "",
    ) -> ProviderTurnResult:
        failed_providers: List[str] = []
        op_mode = self.mode_manager.get_mode()

        # ── Step 1: Groq Multi-Model Intelligence Pool (Internet & Adaptive) ──
        groq_permitted, groq_mode_reason = self.mode_manager.validate_provider_request("groq")
        if groq_permitted:
            groq_allowed, groq_budget_msg = self.budget.can_use_provider("groq")
            if groq_allowed and self.groq.is_available():
                candidates = self.model_manager.select_candidate_models(messages)
                if not candidates:
                    candidates = [self.groq.model]
                max_attempts = min(3, len(candidates))

                for idx, model_id in enumerate(candidates[:max_attempts]):
                    friendly = friendly_model_name(model_id)
                    self._emit_status(
                        status_callback,
                        "groq",
                        "running",
                        f"Groq is running — {friendly}",
                    )
                    t0 = time.perf_counter()
                    try:
                        try:
                            turn = self.groq.generate_with_tools(
                                messages,
                                tools=tools,
                                model_override=model_id,
                            )
                        except TypeError:
                            # Mocked GroqProvider in legacy tests without model_override kwarg
                            turn = self.groq.generate_with_tools(messages, tools=tools)

                        mc = turn.model_content if isinstance(turn.model_content, dict) else {}
                        usage = mc.get("usage", {})
                        hdrs = mc.get("headers", {})
                        ptok = int(usage.get("prompt_tokens", 0))
                        otok = int(usage.get("output_tokens", 0))
                        ttok = int(usage.get("total_tokens", 0))
                        self.budget.record_request(
                            provider="groq",
                            prompt_tokens=ptok,
                            output_tokens=otok,
                            total_tokens=ttok,
                        )
                        self.model_manager.record_success(
                            model_id=model_id,
                            prompt_tokens=ptok,
                            output_tokens=otok,
                            total_tokens=ttok,
                            headers=hdrs,
                            task_id=request_id,
                        )
                        logger.info(
                            "Provider routing: executed via provider=groq model=%s mode=%s req=%s",
                            model_id,
                            op_mode,
                            request_id or "none",
                        )
                        return ProviderTurnResult(
                            turn=turn,
                            provider_used="groq",
                            fallback_used=(idx > 0),
                            failed_providers=failed_providers,
                        )
                    except (GroqConfigError, GroqUnavailableError, GroqError) as exc:
                        dur_ms = (time.perf_counter() - t0) * 1000.0
                        code = getattr(exc, "status_code", None)
                        cat = getattr(exc, "category", "error")
                        hdrs = getattr(exc, "headers", None)
                        self.model_manager.record_failure(
                            model_id=model_id,
                            status_code=code,
                            reason=str(exc),
                            headers=hdrs,
                            task_id=request_id,
                        )
                        logger.warning(
                            "Provider failure provider=groq req=%s status=%s category=%s duration_ms=%.1f model=%s detail=%s",
                            request_id or "none",
                            code,
                            cat,
                            dur_ms,
                            model_id,
                            exc,
                        )
                        if code == 404:
                            self.model_manager.discover_models(force=True)
                        # Do NOT rotate models on 401/403 auth or 400 invalid schema
                        if code in {401, 403, 400} or cat in {"auth", "missing_credentials", "invalid_request"}:
                            break
                        # Switch to next eligible Groq model if available
                        if idx + 1 < max_attempts:
                            next_friendly = friendly_model_name(candidates[idx + 1])
                            switch_msg = f"{friendly} unavailable ({code or cat}). Switching to {next_friendly}."
                            self.model_manager.note_switch(switch_msg)
                            self._emit_status(status_callback, "groq", "switching", switch_msg)
                            continue

                failed_providers.append("groq")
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
        else:
            logger.info("Groq blocked by %s mode (%s).", op_mode, groq_mode_reason)

        # ── Step 2: Google Gemini Fallback (Internet & Adaptive) ──────────────
        gem_permitted, gem_mode_reason = self.mode_manager.validate_provider_request("gemini")
        if gem_permitted:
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
        else:
            logger.info("Gemini blocked by %s mode (%s).", op_mode, gem_mode_reason)

        # ── Step 3: Local Ollama / Qwen (Private & Adaptive only; NEVER Internet)
        ollama_permitted, _ = self.mode_manager.validate_provider_request("ollama")
        allow_local = ollama_permitted and (op_mode == "private" or self.local_fallback_enabled)
        if allow_local and self.fallback is not None and self.fallback.is_available():
            local_model = getattr(self.fallback, "model", "") or "Qwen"
            self._emit_status(
                status_callback,
                "ollama",
                "running",
                f"Local Ollama ({local_model}) is running",
            )
            try:
                turn = self.fallback.generate_with_tools(messages, tools=tools)
                return ProviderTurnResult(
                    turn=turn,
                    provider_used=self.fallback.name,
                    fallback_used=(op_mode != "private"),
                    failed_providers=failed_providers,
                )
            except Exception as exc:
                failed_providers.append("ollama")
                logger.warning("Local Ollama fallback failed: %s", exc)
                self._emit_status(
                    status_callback,
                    "ollama",
                    "unavailable",
                    "Local Ollama model failed to respond.",
                )

        # ── All Permitted Providers Unavailable ───────────────────────────────
        if op_mode == "private":
            user_msg = (
                "Private Mode is active and external Cloud AI (Groq/Gemini) is blocked. "
                "Local Ollama / Qwen is currently unavailable or not running. "
                "Start Ollama with your Qwen model or switch to Adaptive/Internet Mode."
            )
        elif failed_providers == ["gemini"]:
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
