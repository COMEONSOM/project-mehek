# services/ai/router.py

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

from services.ai.llm import LLMClient, get_default_client


class RouteType(str, Enum):
    CHAT = "chat"
    MEMORY = "memory"
    AUTOMATION = "automation"
    VOICE = "voice"
    PLANNING = "planning"
    VISION = "vision"
    SYSTEM = "system"


@dataclass
class RouteResult:
    route: RouteType
    confidence: float
    action: str
    arguments: Dict[str, Any]
    raw: Dict[str, Any]


class CommandRouter:
    """
    Classifies a user command into a route and structured arguments.

    Example:
        router = CommandRouter()
        result = router.route("Open VS Code and start my project")
    """

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or get_default_client()

    def route(
        self,
        command: str,
        *,
        context: Optional[List[Dict[str, str]]] = None,
    ) -> RouteResult:
        """
        Route a command into one of the app's core domains.
        """
        system_prompt = self._system_prompt()

        messages = [{"role": "system", "content": system_prompt}]
        if context:
            messages.extend(context)
        messages.append(
            {
                "role": "user",
                "content": f"Classify this command:\n\n{command}",
            }
        )

        data = self.llm.chat_json(messages)

        route_name = str(data.get("route", "chat")).lower()
        if route_name not in RouteType._value2member_map_:
            route_name = "chat"

        confidence = data.get("confidence", 0.5)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.5

        action = str(data.get("action", "respond"))
        arguments = data.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}

        return RouteResult(
            route=RouteType(route_name),
            confidence=max(0.0, min(1.0, confidence)),
            action=action,
            arguments=arguments,
            raw=data,
        )

    def route_batch(self, commands: List[str]) -> List[RouteResult]:
        """
        Route multiple commands one by one.
        """
        return [self.route(command) for command in commands]

    @staticmethod
    def _system_prompt() -> str:
        return """
You are a command router for a personal AI assistant.

Your job is to classify the user's request into exactly one route:
- chat: general conversation, explanation, question answering
- memory: save, recall, update, or search personal memory
- automation: open apps, click buttons, type text, run tasks, browser actions, file actions
- voice: speech input/output, wake word, audio handling
- planning: schedules, reminders, task decomposition, step-by-step plans
- vision: screenshots, screen reading, image understanding, OCR, UI inspection
- system: system settings, hardware, OS-level actions, safety-sensitive operations

Return valid JSON with this shape:
{
  "route": "chat|memory|automation|voice|planning|vision|system",
  "confidence": 0.0,
  "action": "short verb phrase describing the task",
  "arguments": {
    "key": "value"
  }
}

Rules:
- Choose the single best route.
- Keep arguments minimal but useful.
- If the user asks for something risky, use "system".
- If the user asks to remember something, use "memory".
- If the user asks to do something on the computer or browser, use "automation".
- If the user asks to analyze the screen or image, use "vision".
- If unsure, use "chat" with lower confidence.
""".strip()


def route_command(
    command: str,
    *,
    context: Optional[List[Dict[str, str]]] = None,
    llm: Optional[LLMClient] = None,
) -> RouteResult:
    """
    Convenience helper for direct use.
    """
    return CommandRouter(llm=llm).route(command, context=context)