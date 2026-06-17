from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Generator, List, Optional

from dotenv import load_dotenv
from ollama import chat

load_dotenv()

Message = Dict[str, str]
StatusCallback = Optional[Callable[[str], None]]


@dataclass
class LLMConfig:
    """
    Configuration for Mehek's local LLM.
    """

    model: str = "qwen3:8b"
    temperature: float = 0.7
    num_ctx: int = 8192
    think: bool = False

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
            temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.7")),
            num_ctx=int(os.getenv("OLLAMA_CONTEXT", "8192")),
            think=os.getenv("OLLAMA_THINK", "false").strip().lower()
            in {"1", "true", "yes", "on"},
        )


class LLMClient:
    """
    Local Ollama-powered LLM client.
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()

    def chat(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        think: Optional[bool] = None,
        status_callback: StatusCallback = None,
    ) -> str:
        """
        Standard chat completion.
        """
        self._emit_status(status_callback, "Mehek is thinking...")

        response = chat(
            model=model or self.config.model,
            messages=messages,
            think=self.config.think if think is None else think,
            options={
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
            },
        )

        return self._extract_content(response).strip()

    def stream_chat(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        think: Optional[bool] = None,
        status_callback: StatusCallback = None,
    ) -> Generator[str, None, None]:
        """
        Stream model output token by token.
        """
        self._emit_status(status_callback, "Mehek is thinking...")

        stream = chat(
            model=model or self.config.model,
            messages=messages,
            think=self.config.think if think is None else think,
            stream=True,
            options={
                "temperature": self.config.temperature,
                "num_ctx": self.config.num_ctx,
            },
        )

        for chunk in stream:
            content = self._extract_content(chunk)
            if content:
                yield content

    def chat_json(
        self,
        messages: List[Message],
        *,
        model: Optional[str] = None,
        think: Optional[bool] = None,
        status_callback: StatusCallback = None,
    ) -> dict[str, Any]:
        """
        Return a best-effort JSON object from the model response.

        This is intentionally forgiving so the planner/router can still work
        even if the model emits imperfect JSON.
        """
        text = self.chat(
            messages,
            model=model,
            think=think,
            status_callback=status_callback,
        )

        parsed = self._parse_json_object(text)
        if isinstance(parsed, dict):
            return parsed

        return {}

    @staticmethod
    def build_messages(
        system: str,
        user: str,
        history: Optional[List[Message]] = None,
    ) -> List[Message]:
        """
        Build a chat message list.
        """
        messages: List[Message] = [
            {
                "role": "system",
                "content": system,
            }
        ]

        if history:
            messages.extend(history)

        messages.append(
            {
                "role": "user",
                "content": user,
            }
        )

        return messages

    @staticmethod
    def _emit_status(status_callback: StatusCallback, message: str) -> None:
        if status_callback:
            status_callback(message)

    @staticmethod
    def _extract_content(response: Any) -> str:
        """
        Support both object-style and dict-style Ollama responses.
        """
        try:
            return response.message.content
        except AttributeError:
            pass

        try:
            return response["message"]["content"]
        except Exception:
            pass

        try:
            message = response.get("message", {})
            if isinstance(message, dict):
                return message.get("content", "")
        except Exception:
            pass

        return ""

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
            candidates.append(text[start:end + 1].strip())

        candidates.append(text)

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                return parsed
            except Exception:
                continue

        return {}


def get_default_client() -> LLMClient:
    """
    Factory helper.
    """
    return LLMClient()
