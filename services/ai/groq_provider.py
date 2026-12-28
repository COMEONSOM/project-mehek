# services/ai/groq_provider.py
"""
Groq Cloud AI Provider (Level 2 Secondary Cloud Provider).

Uses the official `groq` Python SDK with native OpenAI-compatible Function
Calling, bounded timeouts, zero nested retries, and sanitized error reporting.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from google.genai import types
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError

from configs.settings import settings
from services.ai.llm import GeminiTurnResult, Message, ToolCall

logger = logging.getLogger(__name__)


class GroqError(RuntimeError):
    """Base error for Groq provider."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        category: str = "api_error",
        headers: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.category = category
        self.headers = dict(headers) if headers else {}


class GroqConfigError(GroqError):
    """Raised when Groq API key or configuration is missing."""


class GroqUnavailableError(GroqError):
    """Raised when Groq is rate-limited, timed out, or unreachable."""


class GroqProvider:
    """Official Groq SDK provider supporting native Function Calling."""

    name = "groq"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        self.model = (model if model is not None else settings.groq_model).strip()
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.groq_timeout_seconds
        )
        self._client: Optional[Groq] = None

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> Groq:
        if not self.api_key:
            raise GroqConfigError("GROQ_API_KEY is not configured.", category="missing_credentials")
        if self._client is None:
            # max_retries=0 prevents nested retry loops; router handles fallback
            self._client = Groq(
                api_key=self.api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
        return self._client

    def generate_with_tools(
        self,
        messages: List[Message],
        *,
        tools: Optional[List[types.Tool]] = None,
        model_override: Optional[str] = None,
    ) -> GeminiTurnResult:
        client = self._get_client()
        groq_tools = self._convert_tools(tools)
        groq_messages = self._prepare_messages(messages)
        target_model = (model_override or self.model).strip()

        kwargs: Dict[str, Any] = {
            "model": target_model,
            "messages": groq_messages,
            "temperature": settings.gemini_temperature,
            "max_tokens": settings.gemini_max_tokens,
        }
        if groq_tools:
            kwargs["tools"] = groq_tools
            kwargs["tool_choice"] = "auto"

        start = time.perf_counter()
        headers: Dict[str, Any] = {}
        try:
            with_raw = getattr(client.chat.completions, "with_raw_response", None)
            if with_raw is not None:
                raw_resp = with_raw.create(**kwargs)
                headers = dict(getattr(raw_resp, "headers", {}) or {})
                response = raw_resp.parse()
            else:
                response = client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise self._translate_exception(exc) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise GroqUnavailableError("Groq returned an empty response.", category="empty_response")

        msg = choices[0].message
        content = (getattr(msg, "content", None) or "").strip()
        calls = self._extract_tool_calls(msg)
        usage = getattr(response, "usage", None)

        return GeminiTurnResult(
            text="" if calls else content,
            function_calls=calls,
            latency_ms=latency_ms,
            model=target_model,
            finish_reason=str(getattr(choices[0], "finish_reason", "") or ""),
            model_content={
                "assistant_message": msg,
                "headers": headers,
                "usage": {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                },
            },
        )

    def chat(self, messages: List[Message]) -> str:
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=self._prepare_messages(messages),
                temperature=settings.gemini_temperature,
                max_tokens=settings.gemini_max_tokens,
            )
            choices = getattr(response, "choices", None) or []
            if not choices:
                return ""
            return (getattr(choices[0].message, "content", None) or "").strip()
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    def continue_with_tool_results(
        self,
        messages: List[Message],
        *,
        model_content: Any,
        tool_responses: List[Dict[str, Any]],
    ) -> str:
        client = self._get_client()
        groq_msgs: List[Dict[str, Any]] = self._prepare_messages(messages)

        assistant_msg = (
            model_content.get("assistant_message")
            if isinstance(model_content, dict)
            else None
        )
        if assistant_msg is not None:
            tool_calls_payload = []
            for tc in getattr(assistant_msg, "tool_calls", None) or []:
                tool_calls_payload.append(
                    {
                        "id": getattr(tc, "id", "call_0"),
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                )
            groq_msgs.append(
                {
                    "role": "assistant",
                    "content": getattr(assistant_msg, "content", None) or "",
                    "tool_calls": tool_calls_payload,
                }
            )

        for item in tool_responses:
            groq_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or "call_0"),
                    "name": str(item.get("name", "")),
                    "content": json.dumps(item.get("response", {}), ensure_ascii=False),
                }
            )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=groq_msgs,
                temperature=settings.gemini_temperature,
                max_tokens=settings.gemini_max_tokens,
            )
            choices = getattr(response, "choices", None) or []
            return (getattr(choices[0].message, "content", None) or "").strip() if choices else ""
        except Exception as exc:
            raise self._translate_exception(exc) from exc

    @staticmethod
    def _prepare_messages(messages: List[Message]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in messages:
            role = (m.get("role") or "user").strip().lower()
            if role == "model":
                role = "assistant"
            if role not in {"system", "user", "assistant"}:
                role = "user"
            content = (m.get("content") or "").strip()
            if content:
                out.append({"role": role, "content": content})
        return out or [{"role": "user", "content": "Hello"}]

    @classmethod
    def _convert_tools(cls, tools: Optional[List[types.Tool]]) -> List[Dict[str, Any]]:
        if not tools:
            return []
        converted: List[Dict[str, Any]] = []
        for tool in tools:
            for decl in getattr(tool, "function_declarations", None) or []:
                params = cls._normalize_schema(getattr(decl, "parameters", None))
                converted.append(
                    {
                        "type": "function",
                        "function": {
                            "name": decl.name,
                            "description": getattr(decl, "description", "") or decl.name,
                            "parameters": params,
                        },
                    }
                )
        return converted

    @classmethod
    def _normalize_schema(cls, schema: Any) -> Dict[str, Any]:
        if schema is None:
            return {"type": "object", "properties": {}}
        if hasattr(schema, "model_dump"):
            raw = schema.model_dump(exclude_none=True)
        elif isinstance(schema, dict):
            raw = dict(schema)
        else:
            return {"type": "object", "properties": {}}

        def _fix(node: Any) -> Any:
            if isinstance(node, dict):
                out = {}
                for k, v in node.items():
                    if k == "type" and isinstance(v, str):
                        out[k] = v.lower()
                    else:
                        out[k] = _fix(v)
                return out
            if isinstance(node, list):
                return [_fix(x) for x in node]
            return node

        fixed = _fix(raw)
        if "type" not in fixed:
            fixed["type"] = "object"
        if "properties" not in fixed:
            fixed["properties"] = {}
        return fixed

    @staticmethod
    def _extract_tool_calls(msg: Any) -> List[ToolCall]:
        calls: List[ToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            name = str(getattr(fn, "name", "") or "").strip()
            if not name:
                continue
            raw_args = getattr(fn, "arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except Exception:
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append(ToolCall(name=name, args=args, call_id=getattr(tc, "id", None)))
        return calls

    @staticmethod
    def _translate_exception(exc: Exception) -> GroqError:
        if isinstance(exc, GroqError):
            return exc
        resp = getattr(exc, "response", None)
        hdrs = dict(getattr(resp, "headers", {}) or {}) if resp is not None else {}
        if isinstance(exc, RateLimitError):
            return GroqUnavailableError(
                "Groq rate limit or quota reached.",
                status_code=429,
                category="rate_limit",
                headers=hdrs,
            )
        if isinstance(exc, APITimeoutError):
            return GroqUnavailableError("Groq request timed out.", status_code=504, category="timeout")
        if isinstance(exc, APIConnectionError):
            return GroqUnavailableError("Groq connection error.", category="connection")
        if isinstance(exc, APIStatusError):
            code = getattr(exc, "status_code", None)
            if code in {401, 403}:
                return GroqConfigError("Groq authentication failed.", status_code=code, category="auth", headers=hdrs)
            if code == 400:
                return GroqConfigError("Groq rejected invalid request parameters.", status_code=400, category="invalid_request", headers=hdrs)
            if code == 404:
                return GroqUnavailableError("Groq model not found or unavailable.", status_code=404, category="model_not_found", headers=hdrs)
            return GroqUnavailableError(f"Groq service error (HTTP {code}).", status_code=code, category="http_error", headers=hdrs)
        return GroqUnavailableError(f"Groq error: {type(exc).__name__}", category="unknown")
