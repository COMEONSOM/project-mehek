# services/nlu/context.py
"""
Stateful Conversation Context Manager for Contextual Command Composition.

Maintains recent action, target entity, search query, browser, search provider,
Chrome profile, and folder constraints with configurable TTL expiration so
follow-up refinements ('Open in Bing', 'Use Edge instead', 'Use my Work profile',
'Only search in Downloads') compose cleanly without repeating the original target.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ConversationContext:
    last_action: str = ""
    last_target: str = ""
    last_target_category: str = ""  # website | query | application | folder | pdf | document
    last_browser: Optional[str] = None
    last_search_provider: Optional[str] = None
    last_profile: Optional[str] = None
    last_folder: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    updated_at: float = 0.0


class ConversationContextManager:
    """Manages short-term structured task context with TTL expiration."""

    def __init__(self, *, ttl_seconds: float = 180.0) -> None:
        self.ttl_seconds = ttl_seconds
        self._ctx: Optional[ConversationContext] = None

    def get(self) -> Optional[ConversationContext]:
        if self._ctx is None:
            return None
        if (time.monotonic() - self._ctx.updated_at) > self.ttl_seconds:
            self._ctx = None
            return None
        return self._ctx

    def update(
        self,
        *,
        action: str,
        target: str,
        target_category: str,
        browser: Optional[str] = None,
        search_provider: Optional[str] = None,
        profile: Optional[str] = None,
        folder: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> ConversationContext:
        self._ctx = ConversationContext(
            last_action=action,
            last_target=target,
            last_target_category=target_category,
            last_browser=browser,
            last_search_provider=search_provider,
            last_profile=profile,
            last_folder=folder,
            parameters=dict(parameters or {}),
            updated_at=time.monotonic(),
        )
        return self._ctx

    def clear(self) -> None:
        self._ctx = None
