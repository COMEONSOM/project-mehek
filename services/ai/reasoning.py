# services/ai/reasoning.py
"""
Chain-of-thought reasoning for Mehek.

When a request is ambiguous or complex, the Reasoner thinks it through
step by step before producing the final answer.  This is separate from
the Planner (which breaks tasks into executable steps) — the Reasoner
is for understanding *what* the user actually wants before planning starts.

Usage:
    reasoner = Reasoner()
    result = reasoner.think("remind me to call the dentist sometime next week")
    print(result.intent)        # "set_reminder"
    print(result.clarified)     # "Schedule a reminder for calling the dentist..."
    print(result.confidence)    # 0.9
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from services.ai.llm import LLMClient, get_default_client


@dataclass
class ReasoningResult:
    """Output from the reasoning step."""
    intent: str
    clarified: str
    assumptions: List[str]
    confidence: float
    needs_clarification: bool
    clarification_question: str
    raw: Dict[str, Any] = field(default_factory=dict)


class Reasoner:
    """
    Understands what the user *actually* wants, handling ambiguity
    before the Router and Planner take over.

    Example:
        reasoner = Reasoner()
        result = reasoner.think("open that thing we were working on yesterday")
        # → clarified = "Open the last VS Code project or file accessed yesterday"
    """

    def __init__(self, llm: Optional[LLMClient] = None) -> None:
        self.llm = llm or get_default_client()

    def think(
        self,
        user_input: str,
        *,
        memory_context: Optional[List[str]] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> ReasoningResult:
        """
        Analyse user input and return a clarified intent with confidence.

        Args:
            user_input: The raw user message or voice command.
            memory_context: Relevant facts recalled from ChromaDB memory.
            conversation_history: Recent chat turns for context.
        """
        context_block = ""
        if memory_context:
            context_block = "\n\nRelevant facts about the user:\n" + "\n".join(
                f"- {m}" for m in memory_context
            )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self._system_prompt() + context_block}
        ]

        if conversation_history:
            messages.extend(conversation_history[-6:])  # last 3 turns

        messages.append({"role": "user", "content": user_input})

        data = self.llm.chat_json(messages)

        confidence = data.get("confidence", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.5

        assumptions = data.get("assumptions", [])
        if not isinstance(assumptions, list):
            assumptions = []

        return ReasoningResult(
            intent=str(data.get("intent", "unknown")),
            clarified=str(data.get("clarified", user_input)),
            assumptions=[str(a) for a in assumptions],
            confidence=confidence,
            needs_clarification=bool(data.get("needs_clarification", False)),
            clarification_question=str(data.get("clarification_question", "")),
            raw=data,
        )

    def should_proceed(self, result: ReasoningResult, *, threshold: float = 0.6) -> bool:
        """
        Returns True if confidence is high enough to proceed without asking the user.
        """
        return result.confidence >= threshold and not result.needs_clarification

    @staticmethod
    def _system_prompt() -> str:
        return """
You are the reasoning layer for a personal AI assistant named Mehek.

Your job: understand exactly what the user wants before any action is taken.

Analyse the user's message and return valid JSON:
{
  "intent": "short snake_case label for the task",
  "clarified": "a clear, unambiguous restatement of the request",
  "assumptions": ["assumption 1", "assumption 2"],
  "confidence": 0.0,
  "needs_clarification": false,
  "clarification_question": ""
}

Rules:
- intent: use labels like open_app, create_file, search_web, set_reminder,
  write_code, send_message, remember_fact, answer_question, control_media, etc.
- clarified: rewrite the request removing pronouns, vague references, and
  colloquialisms. Use the user's name if known.
- assumptions: list any you had to make (e.g. "user means VS Code when they say
  'editor'").
- confidence: 0.0 = no idea, 1.0 = totally clear.
- needs_clarification: true only if you genuinely cannot proceed without the
  user's answer (very rare).
- clarification_question: one focused question, if needs_clarification is true.
""".strip()


def quick_reason(user_input: str) -> ReasoningResult:
    """Convenience helper."""
    return Reasoner().think(user_input)