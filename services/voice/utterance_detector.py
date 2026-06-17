"""
services/voice/utterance_detector.py

Determines whether a transcript sounds like a complete thought or
whether the user is likely mid-sentence.

The goal: don't reply too early. It's better to wait 200ms extra than
to interrupt the user's thought.

How it works:
    1. Hard INCOMPLETE signals: transcript ends with a connector word
       ("and", "but", "so", "because", "also", ...) — always wait more.

    2. Soft INCOMPLETE signals: very short transcript (< 4 words),
       no closing punctuation, question left open — apply a confidence
       penalty and require a higher minimum confidence to reply.

    3. Hard COMPLETE signals: ends with terminal punctuation (. ! ?),
       contains a clear complete predicate, is a known short-form
       command ("yes", "no", "stop", ...).

    4. Default: treat as complete after the configured word threshold
       so we don't wait forever on longer statements.

This is intentionally rule-based. A lightweight LLM call for utterance
detection adds unacceptable latency and is unnecessary.
"""

from __future__ import annotations

import re

# ── Threshold ─────────────────────────────────────────────────────────── #

# Minimum words before we consider a transcript potentially complete
MIN_WORDS_FOR_COMPLETION = 3

# Words that, when a transcript ends with them, signal the user isn't done
_DANGLING_CONNECTORS: frozenset[str] = frozenset({
    "and", "but", "so", "because", "because of", "since", "although",
    "however", "also", "then", "or", "nor", "yet", "for", "as",
    "when", "while", "if", "unless", "until", "after", "before",
    "though", "even", "like", "plus", "well", "actually", "basically",
    "i", "the", "a", "an", "to", "in", "on", "at", "by", "with",
    "that", "which", "who", "whose", "where",
})

# Short commands that are always complete regardless of length
_ALWAYS_COMPLETE: frozenset[str] = frozenset({
    "yes", "no", "stop", "continue", "ok", "okay", "sure", "thanks",
    "thank you", "bye", "goodbye", "exit", "quit",
    "go on", "keep going", "never mind", "nevermind",
    "i don't know", "i dont know", "not sure", "good morning",
    "good evening", "good night", "hello", "hi",
})

# Trailing punctuation that signals completion
_TERMINAL_PUNCT_RE = re.compile(r"[.!?]\s*$")

# Patterns that indicate an incomplete question (open wh-question with no answer)
_OPEN_QUESTION_RE = re.compile(
    r"\b(?:what|where|when|why|who|how)\s+(?:is|are|was|were|do|does|did|can|could|would|should)\s*$",
    re.I,
)


class UtteranceDetector:
    """
    Stateless utterance completeness detector.

    Usage:
        if UtteranceDetector.is_complete(transcript):
            # reply now
        else:
            # keep listening
    """

    @classmethod
    def is_complete(cls, text: str) -> bool:
        """
        Returns True if the transcript appears to be a complete thought.
        Returns False if the user seems to still be speaking.
        """
        if not text:
            return False

        text = text.strip()
        lower = text.lower().rstrip(" .,!?")

        # ── Hard complete: short command ────────────────────────────── #
        if lower in _ALWAYS_COMPLETE:
            return True

        words = text.split()
        word_count = len(words)

        # ── Hard incomplete: too short and no terminal punct ────────── #
        if word_count < MIN_WORDS_FOR_COMPLETION:
            # Allow very short utterances only if they have clear terminal punct
            if not _TERMINAL_PUNCT_RE.search(text):
                return False

        # ── Hard incomplete: ends with a dangling connector ─────────── #
        last_word = words[-1].lower().rstrip(".,!?;:-")
        if last_word in _DANGLING_CONNECTORS:
            return False

        # Two-word dangling: "because of", "even though", etc.
        if word_count >= 2:
            last_two = (words[-2] + " " + words[-1]).lower().rstrip(".,!?;:-")
            if last_two in _DANGLING_CONNECTORS:
                return False

        # ── Hard incomplete: open wh-question with no resolution ────── #
        if _OPEN_QUESTION_RE.search(text):
            return False

        # ── Soft complete: ends with terminal punctuation ────────────── #
        if _TERMINAL_PUNCT_RE.search(text):
            return True

        # ── Default: treat as complete once long enough ──────────────── #
        # For statements without punctuation (common in STT output),
        # if we have >= MIN_WORDS words and no danglers, assume done.
        if word_count >= MIN_WORDS_FOR_COMPLETION:
            return True

        return False

    @classmethod
    def should_keep_listening(cls, text: str) -> bool:
        """Inverse of is_complete, with explicit name for readability."""
        return not cls.is_complete(text)

    @classmethod
    def completion_reason(cls, text: str) -> str:
        """
        Debug helper: returns a string explaining the completeness decision.
        Not used in production — call from tests or debug mode.
        """
        if not text:
            return "empty transcript"

        text = text.strip()
        lower = text.lower().rstrip(" .,!?")
        words = text.split()
        word_count = len(words)

        if lower in _ALWAYS_COMPLETE:
            return f"COMPLETE: known short command ({lower!r})"

        if word_count < MIN_WORDS_FOR_COMPLETION and not _TERMINAL_PUNCT_RE.search(text):
            return f"INCOMPLETE: only {word_count} words, no terminal punct"

        last_word = words[-1].lower().rstrip(".,!?;:-")
        if last_word in _DANGLING_CONNECTORS:
            return f"INCOMPLETE: ends with connector {last_word!r}"

        if _OPEN_QUESTION_RE.search(text):
            return "INCOMPLETE: open wh-question"

        if _TERMINAL_PUNCT_RE.search(text):
            return "COMPLETE: ends with terminal punctuation"

        if word_count >= MIN_WORDS_FOR_COMPLETION:
            return f"COMPLETE: {word_count} words, no incomplete signals"

        return "INCOMPLETE: fell through all checks"