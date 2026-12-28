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


class OllamaError(RuntimeError):
    """Base error for local Ollama provider failures."""


class OllamaUnavailableError(OllamaError):
    """Raised when the local Ollama server or configured model is unreachable."""


class OllamaTimeoutError(OllamaError):
    """Raised when a local Ollama inference request exceeds its read timeout."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an incomplete, empty, or malformed response."""


def _normalize_ollama_base_url(raw_url: str) -> str:
    url = (raw_url or "http://127.0.0.1:11434").strip().rstrip("/")
    for suffix in ("/v1", "/api"):
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url or "http://127.0.0.1:11434"


class LocalAIProvider:
    """Local Ollama + Qwen provider for Private Mode and Adaptive Mode fallback."""

    name = "ollama"

    # Lifecycle & inference states
    STATE_SERVER_READY = "OLLAMA_SERVER_READY"
    STATE_MODEL_AVAILABLE = "QWEN_MODEL_AVAILABLE"
    STATE_MODEL_LOADING = "MODEL_LOADING"
    STATE_INFERENCE_RUNNING = "INFERENCE_RUNNING"
    STATE_INFERENCE_COMPLETED = "INFERENCE_COMPLETED"
    STATE_INFERENCE_FAILED = "INFERENCE_FAILED"

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        connect_timeout_seconds: Optional[float] = None,
        health_timeout_seconds: Optional[float] = None,
        api_mode: str = "native",
    ) -> None:
        self.base_url = _normalize_ollama_base_url(base_url or settings.ollama_base_url)
        self.configured_model = (model if model is not None else settings.ollama_model).strip()
        self.model = self.configured_model
        self.connect_timeout_seconds = float(
            connect_timeout_seconds
            if connect_timeout_seconds is not None
            else settings.ollama_connect_timeout_seconds
        )
        self.health_timeout_seconds = float(
            health_timeout_seconds
            if health_timeout_seconds is not None
            else settings.ollama_health_timeout_seconds
        )
        self.timeout_seconds = float(
            timeout_seconds
            if timeout_seconds is not None
            else settings.ollama_inference_timeout_seconds
        )
        self.api_mode = api_mode if api_mode in {"native", "openai"} else "native"
        self.state: str = ""
        self.server_ready: bool = False
        self.model_available: bool = False
        self.last_error: str = ""

    def _inference_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_timeout_seconds,
            read=self.timeout_seconds,
            write=self.connect_timeout_seconds,
            pool=self.connect_timeout_seconds,
        )

    def _fetch_installed_models(self) -> List[str]:
        """Lightweight readiness check using /api/tags with /v1/models fallback."""
        try:
            resp = httpx.get(
                f"{self.base_url}/api/tags",
                timeout=self.health_timeout_seconds,
            )
            if resp.status_code == 200:
                self.server_ready = True
                self.state = self.STATE_SERVER_READY
                return [
                    str(m.get("name", "")).strip()
                    for m in (resp.json().get("models") or [])
                    if m.get("name")
                ]
        except Exception:
            pass

        resp = httpx.get(
            f"{self.base_url}/v1/models",
            timeout=self.health_timeout_seconds,
        )
        if resp.status_code != 200:
            self.server_ready = False
            return []
        self.server_ready = True
        self.state = self.STATE_SERVER_READY
        return [
            str(m.get("id", "")).strip()
            for m in (resp.json().get("data") or [])
            if m.get("id")
        ]

    @staticmethod
    def _match_model_name(configured: str, installed: List[str]) -> str:
        if not configured:
            return ""
        if configured in installed:
            return configured
        cfg_low = configured.lower()
        for m in installed:
            if m.lower() == cfg_low or m.lower().startswith(f"{cfg_low}:"):
                return m
        return ""

    def _resolve_model(self) -> str:
        installed = self._fetch_installed_models()
        if not installed:
            self.model_available = False
            return ""
        if self.configured_model:
            matched = self._match_model_name(self.configured_model, installed)
            if matched:
                self.model = matched
                self.model_available = True
                self.state = self.STATE_MODEL_AVAILABLE
                return self.model
            self.model_available = False
            return ""
        # Prefer installed Qwen model (e.g. qwen3:8b, qwen3.5:2b)
        qwen = [m for m in installed if "qwen" in m.lower()]
        self.model = qwen[0] if qwen else installed[0]
        self.model_available = bool(self.model)
        if self.model_available:
            self.state = self.STATE_MODEL_AVAILABLE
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
            self.server_ready = False

        selected = ""
        if self.configured_model:
            selected = self._match_model_name(self.configured_model, installed_models) or self.configured_model
        elif installed_models:
            selected = next(
                (m for m in installed_models if "qwen" in m.lower()),
                installed_models[0],
            )
        qwen_available = any("qwen" in m.lower() for m in installed_models)
        if service_running and (selected in installed_models or qwen_available):
            self.model_available = True
            self.state = self.STATE_MODEL_AVAILABLE
        return {
            "ollama_installed": installed_bin or service_running,
            "service_running": service_running,
            "server_ready": service_running,
            "base_url": self.base_url,
            "installed_models": installed_models,
            "selected_model": selected,
            "qwen_available": qwen_available,
            "state": self.state or (self.STATE_SERVER_READY if service_running else "OFFLINE"),
            "last_error": self.last_error,
        }

    def is_available(self) -> bool:
        try:
            return bool(self._resolve_model())
        except Exception:
            self.server_ready = False
            self.model_available = False
            return False

    @staticmethod
    def _serialize_messages(messages: List[Message]) -> List[Dict[str, str]]:
        serialized: List[Dict[str, str]] = []
        for m in messages:
            role = str(m.get("role") or "user").strip().lower()
            if role not in {"system", "user", "assistant", "tool"}:
                role = "user"
            content = m.get("content")
            if content is None:
                content = ""
            serialized.append({"role": role, "content": str(content)})
        return serialized

    def _build_native_payload(
        self,
        *,
        model: str,
        messages: List[Message],
        tools: Optional[List[types.Tool]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": self._serialize_messages(messages),
            "stream": False,
            "options": {
                "temperature": settings.ollama_temperature,
                "num_ctx": settings.ollama_context,
            },
        }
        ollama_tools = GroqProvider._convert_tools(tools) if tools else []
        if ollama_tools:
            payload["tools"] = ollama_tools
        return payload

    def _build_openai_payload(
        self,
        *,
        model: str,
        messages: List[Message],
        tools: Optional[List[types.Tool]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": self._serialize_messages(messages),
            "stream": False,
            "temperature": settings.ollama_temperature,
        }
        ollama_tools = GroqProvider._convert_tools(tools) if tools else []
        if ollama_tools:
            payload["tools"] = ollama_tools
        return payload

    @staticmethod
    def _parse_tool_calls(raw_calls: Any) -> List[ToolCall]:
        calls: List[ToolCall] = []
        for tc in raw_calls or []:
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
            calls.append(
                ToolCall(
                    name=name,
                    args=dict(raw_args) if isinstance(raw_args, dict) else {},
                    call_id=tc.get("id"),
                )
            )
        return calls

    @classmethod
    def _parse_native_response(cls, data: Dict[str, Any]) -> tuple[str, List[ToolCall]]:
        if not isinstance(data, dict):
            raise OllamaResponseError("Invalid response payload from local Ollama.")
        if data.get("error"):
            raise OllamaResponseError(f"Ollama error: {data['error']}")
        if data.get("done") is False:
            raise OllamaResponseError("Local Ollama returned an incomplete response (done=false).")

        msg = data.get("message") or {}
        if not isinstance(msg, dict):
            raise OllamaResponseError("Local Ollama response is missing the message object.")

        # Never expose or persist msg["thinking"]; extract only user-facing msg["content"]
        content = str(msg.get("content") or "").strip()
        calls = cls._parse_tool_calls(msg.get("tool_calls"))
        if not content and not calls:
            raise OllamaResponseError("Local Ollama returned an empty response.")
        return content, calls

    @classmethod
    def _parse_openai_response(cls, data: Dict[str, Any]) -> tuple[str, List[ToolCall]]:
        if not isinstance(data, dict):
            raise OllamaResponseError("Invalid OpenAI-compatible response payload from local Ollama.")
        if data.get("error"):
            raise OllamaResponseError(f"Ollama error: {data['error']}")
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise OllamaResponseError("Local Ollama OpenAI-compatible response has no choices.")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        calls = cls._parse_tool_calls(msg.get("tool_calls"))
        if not content and not calls:
            raise OllamaResponseError("Local Ollama returned an empty response.")
        return content, calls

    def _post_chat(
        self,
        *,
        model: str,
        messages: List[Message],
        tools: Optional[List[types.Tool]] = None,
    ) -> tuple[str, List[ToolCall], float]:
        if self.api_mode == "openai":
            url = f"{self.base_url}/v1/chat/completions"
            payload = self._build_openai_payload(model=model, messages=messages, tools=tools)
            parser = self._parse_openai_response
        else:
            url = f"{self.base_url}/api/chat"
            payload = self._build_native_payload(model=model, messages=messages, tools=tools)
            parser = self._parse_native_response

        self.state = self.STATE_INFERENCE_RUNNING
        self.last_error = ""
        t0 = time.perf_counter()
        try:
            resp = httpx.post(url, json=payload, timeout=self._inference_timeout())
            resp.raise_for_status()
            data = resp.json()
            content, calls = parser(data)
            self.state = self.STATE_INFERENCE_COMPLETED
            return content, calls, (time.perf_counter() - t0) * 1000.0
        except httpx.TimeoutException as exc:
            self.state = self.STATE_INFERENCE_FAILED
            self.last_error = f"Local inference timed out after {int(self.timeout_seconds)}s."
            raise OllamaTimeoutError(self.last_error) from exc
        except httpx.ConnectError as exc:
            self.server_ready = False
            self.state = self.STATE_INFERENCE_FAILED
            self.last_error = f"Cannot connect to local Ollama at {self.base_url}."
            raise OllamaUnavailableError(self.last_error) from exc
        except httpx.HTTPStatusError as exc:
            self.state = self.STATE_INFERENCE_FAILED
            self.last_error = f"Local Ollama HTTP {exc.response.status_code}."
            raise OllamaResponseError(self.last_error) from exc
        except OllamaError:
            self.state = self.STATE_INFERENCE_FAILED
            raise
        except Exception as exc:
            self.state = self.STATE_INFERENCE_FAILED
            self.last_error = f"Failed to parse local Ollama response: {exc}"
            raise OllamaResponseError(self.last_error) from exc

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
    ) -> GeminiTurnResult:
        target_model = self._resolve_model()
        if not target_model:
            self.state = self.STATE_INFERENCE_FAILED
            raise OllamaUnavailableError(
                f"Configured local Ollama model '{self.configured_model or 'qwen'}' is not available at {self.base_url}."
            )

        content, calls, latency_ms = self._post_chat(
            model=target_model,
            messages=messages,
            tools=tools,
        )
        return GeminiTurnResult(
            text="" if calls else content,
            function_calls=calls,
            latency_ms=latency_ms,
            model=target_model,
        )

    def chat(self, messages: List[Message]) -> str:
        target_model = self._resolve_model()
        if not target_model:
            self.state = self.STATE_INFERENCE_FAILED
            raise OllamaUnavailableError(
                f"Configured local Ollama model '{self.configured_model or 'qwen'}' is not available at {self.base_url}."
            )
        content, _, _ = self._post_chat(model=target_model, messages=messages, tools=None)
        return content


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
        ollama_failure_reason = ""
        if allow_local and self.fallback is not None and self.fallback.is_available():
            local_model = getattr(self.fallback, "model", "") or settings.ollama_model or "Qwen"
            self._emit_status(
                status_callback,
                "ollama",
                "running",
                f"Ollama / {local_model} — Local inference started",
            )
            try:
                turn = self.fallback.generate_with_tools(messages, tools=tools)
                return ProviderTurnResult(
                    turn=turn,
                    provider_used=self.fallback.name,
                    fallback_used=(op_mode != "private"),
                    failed_providers=failed_providers,
                )
            except OllamaTimeoutError as exc:
                failed_providers.append("ollama")
                ollama_failure_reason = str(exc)
                logger.warning("Local Ollama inference timed out: %s", exc)
                self._emit_status(
                    status_callback,
                    "ollama",
                    "timeout",
                    f"Ollama / {local_model} — Local inference timed out",
                )
            except OllamaResponseError as exc:
                failed_providers.append("ollama")
                ollama_failure_reason = str(exc)
                logger.warning("Local Ollama response parsing failed: %s", exc)
                self._emit_status(
                    status_callback,
                    "ollama",
                    "error",
                    f"Ollama / {local_model} — Local inference failed",
                )
            except Exception as exc:
                failed_providers.append("ollama")
                ollama_failure_reason = str(exc)
                logger.warning("Local Ollama fallback failed: %s", exc)
                self._emit_status(
                    status_callback,
                    "ollama",
                    "unavailable",
                    f"Ollama / {local_model} — Local inference failed",
                )

        # ── All Permitted Providers Unavailable ───────────────────────────────
        if op_mode == "private":
            if ollama_failure_reason:
                user_msg = (
                    f"Private Mode is active (external Cloud AI blocked). "
                    f"Local Ollama / Qwen encountered an error: {ollama_failure_reason}"
                )
            else:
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
