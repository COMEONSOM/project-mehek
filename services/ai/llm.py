from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from configs.settings import settings

logger = logging.getLogger(__name__)

Message = Dict[str, str]
StatusCallback = Optional[Callable[[str], None]]


class GeminiError(RuntimeError):
    """Base error for Gemini API interactions."""


class GeminiConfigError(GeminiError):
    """Raised when Gemini API credentials or configuration are missing."""


class GeminiConnectionError(GeminiError):
    """Raised when Gemini API is unreachable (offline / timeout / network)."""


@dataclass
class ToolCall:
    """Structured function call returned by Gemini."""

    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    call_id: Optional[str] = None


@dataclass
class GeminiTurnResult:
    """Result of a single Gemini generation turn (text and/or tool calls)."""

    text: str = ""
    function_calls: List[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str = ""
    model_content: Optional[Any] = None


@dataclass
class LLMConfig:
    """Configuration for Mehek's Google Gemini Cloud LLM."""

    api_key: str = ""
    model: str = "gemini-3.8-flash"
    temperature: float = 0.4
    max_output_tokens: int = 1200
    timeout_seconds: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            temperature=settings.gemini_temperature,
            max_output_tokens=settings.gemini_max_tokens,
            timeout_seconds=settings.gemini_timeout_seconds,
            max_retries=settings.gemini_max_retries,
        )


class LLMClient:
    """
    Google Gemini Cloud LLM client using the official `google-genai` SDK.

    Supports:
    - standard chat and JSON responses
    - streaming text responses
    - native Gemini Function Calling
    - timeouts, bounded retries, and graceful offline/credential errors
    """

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._client: Optional[genai.Client] = None

    def is_configured(self) -> bool:
        return bool(self.config.api_key)

    def _get_client(self) -> genai.Client:
        if not self.config.api_key:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not set. Add it to your .env file to enable AI responses."
            )
        if self._client is None:
            timeout_ms = max(1000, int(self.config.timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=self.config.api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._client

    # ------------------------------------------------------------------ #
    # Public generation methods                                          #
    # ------------------------------------------------------------------ #

    def chat(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        status_callback: StatusCallback = None,
    ) -> str:
        """Standard non-streaming chat completion."""
        self._emit_status(status_callback, "Mehek is thinking...")
        system_instruction, contents = self._prepare_messages(messages)
        config = self._build_config(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        response = self._call_with_retry(
            lambda client: client.models.generate_content(
                model=model or self.config.model,
                contents=contents,
                config=config,
            )
        )
        return (getattr(response, "text", None) or "").strip()

    def stream_chat(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        status_callback: StatusCallback = None,
    ) -> Generator[str, None, None]:
        """Stream model output chunk by chunk."""
        self._emit_status(status_callback, "Mehek is thinking...")
        system_instruction, contents = self._prepare_messages(messages)
        config = self._build_config(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        client = self._get_client()

        try:
            stream = client.models.generate_content_stream(
                model=model or self.config.model,
                contents=contents,
                config=config,
            )
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except GeminiError:
            raise
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        status_callback: StatusCallback = None,
    ) -> GeminiTurnResult:
        """
        Single-turn Gemini call with native Function Calling enabled.

        Returns either structured ToolCall objects, a text reply, or both.
        """
        self._emit_status(status_callback, "Mehek is thinking...")
        target_model = model or self.config.model
        system_instruction, contents = self._prepare_messages(messages)
        config = self._build_config(
            system_instruction=system_instruction,
            temperature=temperature,
            tools=tools,
        )

        start = time.perf_counter()
        response = self._call_with_retry(
            lambda client: client.models.generate_content(
                model=target_model,
                contents=contents,
                config=config,
            )
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        function_calls = self._extract_function_calls(response)
        model_content = self._extract_model_content(response)
        text = "" if function_calls else self._extract_text_safe(response)

        return GeminiTurnResult(
            text=text,
            function_calls=function_calls,
            latency_ms=latency_ms,
            model=target_model,
            finish_reason=self._extract_finish_reason(response),
            model_content=model_content,
        )

    def continue_with_tool_results(
        self,
        messages: List[Message],
        *,
        model_content: Any,
        tool_responses: List[Dict[str, Any]],
        model: Optional[str] = None,
        status_callback: StatusCallback = None,
    ) -> str:
        """
        Submit structured FunctionResponse parts alongside the preserved
        model_content (candidates[0].content) for follow-up reasoning.
        """
        self._emit_status(status_callback, "Mehek is thinking...")
        system_instruction, contents = self._prepare_messages(messages)
        if model_content is not None:
            contents.append(model_content)

        fn_parts = [
            types.Part.from_function_response(
                name=str(item.get("name", "")),
                response=item.get("response", {}),
            )
            for item in tool_responses
        ]
        if fn_parts:
            contents.append(types.Content(role="user", parts=fn_parts))

        config = self._build_config(system_instruction=system_instruction)
        response = self._call_with_retry(
            lambda client: client.models.generate_content(
                model=model or self.config.model,
                contents=contents,
                config=config,
            )
        )
        return self._extract_text_safe(response)

    def chat_json(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        status_callback: StatusCallback = None,
    ) -> Dict[str, Any]:
        """Return a best-effort JSON object from Gemini."""
        self._emit_status(status_callback, "Mehek is thinking...")
        system_instruction, contents = self._prepare_messages(messages)
        config = self._build_config(
            system_instruction=system_instruction,
            response_mime_type="application/json",
        )
        response = self._call_with_retry(
            lambda client: client.models.generate_content(
                model=model or self.config.model,
                contents=contents,
                config=config,
            )
        )
        text = (getattr(response, "text", None) or "").strip()
        parsed = self._parse_json_object(text)
        return parsed if isinstance(parsed, dict) else {}

    # ------------------------------------------------------------------ #
    # Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _build_config(
        self,
        *,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[types.Tool]] = None,
        response_mime_type: Optional[str] = None,
    ) -> types.GenerateContentConfig:
        kwargs: Dict[str, Any] = {
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_output_tokens": self.config.max_output_tokens,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if tools:
            kwargs["tools"] = tools
            kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        if response_mime_type:
            kwargs["response_mime_type"] = response_mime_type
        return types.GenerateContentConfig(**kwargs)

    def _call_with_retry(self, fn: Callable[[genai.Client], Any]) -> Any:
        client = self._get_client()
        attempts = self.config.max_retries + 1
        last_exc: Optional[Exception] = None

        for attempt in range(attempts):
            try:
                return fn(client)
            except GeminiError:
                raise
            except genai_errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                is_retryable = status_code in {408, 429, 500, 502, 503, 504}
                if not is_retryable or attempt >= attempts - 1:
                    raise self._translate_exception(exc) from exc
                backoff = min(2.0 ** attempt * 0.5, 4.0)
                logger.warning(
                    "Gemini API transient error (code=%s), retrying in %.1fs...",
                    status_code,
                    backoff,
                )
                time.sleep(backoff)
            except Exception as exc:
                last_exc = exc
                if attempt >= attempts - 1 or not self._is_transient_network_error(exc):
                    raise self._translate_exception(exc) from exc
                backoff = min(2.0 ** attempt * 0.5, 4.0)
                logger.warning(
                    "Gemini network error (%s), retrying in %.1fs...",
                    type(exc).__name__,
                    backoff,
                )
                time.sleep(backoff)

        assert last_exc is not None
        raise self._translate_exception(last_exc) from last_exc

    @staticmethod
    def _is_transient_network_error(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return any(
            token in name or token in msg
            for token in ("timeout", "timed out", "temporarily", "connectionreset", "remoteprotocol")
        )

    @staticmethod
    def _translate_exception(exc: Exception) -> GeminiError:
        msg = str(exc)
        lower = msg.lower()
        if "api_key" in lower or "api key" in lower or "permission_denied" in lower or "401" in lower or "403" in lower:
            return GeminiConfigError(f"Gemini authentication failed: {msg}")
        if any(
            tok in lower
            for tok in (
                "name resolution",
                "getaddrinfo",
                "nodename nor servname",
                "network is unreachable",
                "connection error",
                "connecterror",
                "timed out",
                "timeout",
                "offline",
            )
        ):
            return GeminiConnectionError(
                "Unable to reach Google Gemini API. Please check your internet connection."
            )
        return GeminiError(f"Gemini API error: {msg}")

    @staticmethod
    def _prepare_messages(
        messages: List[Message],
    ) -> tuple[Optional[str], List[types.Content]]:
        system_parts: List[str] = []
        contents: List[types.Content] = []

        for msg in messages:
            role = (msg.get("role") or "user").strip().lower()
            content = (msg.get("content") or "").strip()
            if not content:
                continue

            if role == "system":
                system_parts.append(content)
            elif role in {"assistant", "model"}:
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=content)],
                    )
                )
            else:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=content)],
                    )
                )

        if not contents:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Hello")],
                )
            )

        system_instruction = "\n\n".join(system_parts).strip() or None
        return system_instruction, contents

    @staticmethod
    def _extract_model_content(response: Any) -> Optional[Any]:
        try:
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                return getattr(candidates[0], "content", None)
        except Exception:
            pass
        return None

    @staticmethod
    def _extract_function_calls(response: Any) -> List[ToolCall]:
        calls: List[ToolCall] = []
        raw_calls = getattr(response, "function_calls", None)
        if not raw_calls:
            # Also inspect candidates[0].content.parts directly
            try:
                candidates = getattr(response, "candidates", None) or []
                if candidates:
                    content = getattr(candidates[0], "content", None)
                    for part in getattr(content, "parts", None) or []:
                        fc = getattr(part, "function_call", None)
                        if fc is not None:
                            raw_calls = (raw_calls or []) + [fc]
            except Exception:
                pass
        if not raw_calls:
            return calls

        for fc in raw_calls:
            name = str(getattr(fc, "name", "") or "").strip()
            if not name:
                continue
            raw_args = getattr(fc, "args", None)
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            call_id = getattr(fc, "id", None)
            calls.append(ToolCall(name=name, args=args, call_id=call_id))

        return calls

    @staticmethod
    def _extract_text_safe(response: Any) -> str:
        """
        Extract text from candidates[0].content.parts without triggering
        google-genai's non-text-part warning on response.text.
        """
        try:
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                parts_text: List[str] = []
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    parts = getattr(content, "parts", None) or []
                    for part in parts:
                        text = getattr(part, "text", None)
                        if text:
                            parts_text.append(text)
                return "".join(parts_text).strip()
        except Exception:
            pass

        if getattr(response, "function_calls", None):
            return ""

        try:
            return (getattr(response, "text", None) or "").strip()
        except Exception:
            return ""

    @staticmethod
    def _extract_finish_reason(response: Any) -> str:
        try:
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                return str(getattr(candidates[0], "finish_reason", "") or "")
        except Exception:
            pass
        return ""

    @staticmethod
    def build_messages(
        system: str,
        user: str,
        history: Optional[List[Message]] = None,
    ) -> List[Message]:
        messages: List[Message] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user})
        return messages

    @staticmethod
    def _emit_status(status_callback: StatusCallback, message: str) -> None:
        if status_callback:
            status_callback(message)

    @staticmethod
    def _parse_json_object(text: str) -> Any:
        text = (text or "").strip()
        if not text:
            return {}

        candidates: list[str] = []
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.I)
        if fence:
            candidates.append(fence.group(1).strip())

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidates.append(text[start : end + 1].strip())

        candidates.append(text)

        for candidate in candidates:
            try:
                return json.loads(candidate)
            except Exception:
                continue

        return {}


def get_default_client() -> LLMClient:
    """Factory helper."""
    return LLMClient()
