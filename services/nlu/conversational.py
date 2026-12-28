# services/nlu/conversational.py
"""
Lightweight Local Conversational & Correction Intelligence.

Handles greetings, thanks, acknowledgements, goodbyes, and user frustration /
corrections locally with zero cloud API calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|hii+|good\s+(?:morning|afternoon|evening)|namaste|nomoshkar)(?:\s+mehek)?$",
    re.I,
)
_HOW_ARE_YOU_RE = re.compile(r"^how\s+are\s+you(?:\s+doing)?$", re.I)
_THANKS_RE = re.compile(r"^(?:thanks|thank\s+you|thx|ty)(?:\s+mehek)?$", re.I)
_ACK_RE = re.compile(r"^(?:ok|okay|alright|got\s+it|cool|nice|great|sure|fine)$", re.I)
_BYE_RE = re.compile(r"^(?:bye|goodbye|see\s+you|talk\s+to\s+you\s+later)$", re.I)

_FRUSTRATION_RE = re.compile(
    r"\b(dumb|stupid|idiot|useless|not\s+understanding|why\s+are\s+you\s+asking|"
    r"stop\s+repeating|that\s+is\s+wrong|that'?s\s+wrong|not\s+what\s+i\s+meant|"
    r"you\s+don'?t\s+understand)\b",
    re.I,
)


@dataclass(frozen=True)
class ConversationalReply:
    kind: str  # greeting | thanks | ack | bye | frustration
    reply: str
    clears_pending: bool = False


class LocalConversationalHandler:
    """Deterministic handler for trivial conversation and user frustration."""

    def match(self, normalized_text: str, *, user_name: str = "") -> Optional[ConversationalReply]:
        text = (normalized_text or "").strip()
        if not text:
            return None

        who = f" {user_name}" if user_name and user_name.lower() != "you" else ""

        if _GREETING_RE.match(text):
            return ConversationalReply(
                kind="greeting",
                reply=f"Hello{who}. How can I help you?",
            )

        if _HOW_ARE_YOU_RE.match(text):
            return ConversationalReply(
                kind="greeting",
                reply="I'm doing well and ready to help. What would you like to do?",
            )

        if _THANKS_RE.match(text):
            return ConversationalReply(
                kind="thanks",
                reply="You're welcome.",
            )

        if _ACK_RE.match(text):
            return ConversationalReply(
                kind="ack",
                reply="Got it. Let me know what you need next.",
            )

        if _BYE_RE.match(text):
            return ConversationalReply(
                kind="bye",
                reply="Goodbye. I'll be here whenever you need me.",
            )

        if _FRUSTRATION_RE.search(text):
            return ConversationalReply(
                kind="frustration",
                reply="Sorry about that. I've cleared the previous prompt — please tell me what you'd like to do next.",
                clears_pending=True,
            )

        return None
