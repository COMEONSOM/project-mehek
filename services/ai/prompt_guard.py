# services/ai/prompt_guard.py
"""
Optional Prompt Guard Security Classifier (meta-llama/llama-prompt-guard-2-86m).

Strictly separated from the Generative Model Pool:
- Used ONLY for prompt-injection / jailbreak screening when explicitly enabled
  via GROQ_PROMPT_GUARD_ENABLED=true.
- Never used for general conversation, reasoning, or tool selection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from groq import Groq

from configs.settings import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SecurityClassification:
    checked: bool
    is_safe: bool
    label: str  # "BENIGN" | "INJECTION" | "JAILBREAK" | "SKIPPED"
    score: float = 0.0
    model: str = ""


class PromptGuardService:
    """Independent security classifier using Llama Prompt Guard 2 86M."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        self.model = (model if model is not None else settings.groq_prompt_guard_model).strip()
        self.enabled = enabled if enabled is not None else settings.groq_prompt_guard_enabled
        self._client: Optional[Groq] = None

    def is_enabled(self) -> bool:
        return bool(self.enabled and self.api_key and self.model)

    def classify_input(self, text: str) -> SecurityClassification:
        """Screen untrusted text when explicitly enabled; never blocks deterministic commands by default."""
        from services.ai.operating_mode import get_operating_mode_manager

        if not get_operating_mode_manager().is_provider_allowed("groq"):
            return SecurityClassification(checked=False, is_safe=True, label="BLOCKED_PRIVATE_MODE")
        if not self.is_enabled() or not (text or "").strip():
            return SecurityClassification(checked=False, is_safe=True, label="SKIPPED")

        try:
            if self._client is None:
                self._client = Groq(api_key=self.api_key, timeout=8.0, max_retries=0)
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": text}],
                max_tokens=16,
                temperature=0.0,
            )
            raw = ""
            if getattr(resp, "choices", None):
                raw = (getattr(resp.choices[0].message, "content", None) or "").strip()
            upper = raw.upper()
            unsafe = any(tag in upper for tag in ("JAILBREAK", "INJECTION", "MALICIOUS", "UNSAFE"))
            label = "INJECTION" if unsafe else "BENIGN"
            return SecurityClassification(
                checked=True,
                is_safe=not unsafe,
                label=label,
                score=1.0 if unsafe else 0.0,
                model=self.model,
            )
        except Exception as exc:
            logger.debug("Prompt Guard classification skipped due to error: %s", exc)
            return SecurityClassification(checked=False, is_safe=True, label="SKIPPED", model=self.model)
