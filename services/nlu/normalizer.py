# services/nlu/normalizer.py
"""
Deterministic Text Normalization Layer.

Normalizes case, whitespace, punctuation, contractions, polite prefixes,
space-split entity names (e.g. 'whats app' -> 'whatsapp'), and common
Bengali-English mixed transliteration command tokens while preserving the
original raw input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_POLITE_PREFIX_RE = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+|would you\s+|hey mehek[,\s]+|only mehek[,\s]+|mehek[,\s]+)+",
    re.I,
)

_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwhat's\b", re.I), "what is"),
    (re.compile(r"\bi'm\b", re.I), "i am"),
    (re.compile(r"\bdon't\b", re.I), "do not"),
    (re.compile(r"\bcan't\b", re.I), "cannot"),
)

# Common Bengali-English mixed transliteration command verbs -> English equivalents
_TRANSLITERATION_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:kholo|khulo|open\s+koro|chalu\s+koro)\b", re.I), "open"),
    (re.compile(r"\b(?:khujo|khojo|search\s+koro)\b", re.I), "search"),
    (re.compile(r"\b(?:bandho\s+koro|bondho\s+koro)\b", re.I), "close"),
)

# Space-split known entities -> canonical single-token forms
_SPLIT_ENTITY_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwhats\s+app\b", re.I), "whatsapp"),
    (re.compile(r"\bwats\s+app\b", re.I), "whatsapp"),
    (re.compile(r"\byou\s+tube\b", re.I), "youtube"),
    (re.compile(r"\bface\s+book\b", re.I), "facebook"),
    (re.compile(r"\binsta\s+gram\b", re.I), "instagram"),
    (re.compile(r"\blinked\s+in\b", re.I), "linkedin"),
    (re.compile(r"\bgit\s+hub\b", re.I), "github"),
    (re.compile(r"\bg\s+mail\b", re.I), "gmail"),
    (re.compile(r"\bpower\s+shell\b", re.I), "powershell"),
    (re.compile(r"\bvs\s+code\b", re.I), "vscode"),
    (re.compile(r"\bduck\s+duck\s+go\b", re.I), "duckduckgo"),
    (re.compile(r"\bscreen\s+shot\b", re.I), "screenshot"),
)


@dataclass(frozen=True)
class NormalizedText:
    original: str
    normalized: str
    tokens: tuple[str, ...]


class TextNormalizer:
    """Stateless deterministic normalizer for user commands."""

    def normalize(self, text: str) -> NormalizedText:
        original = text or ""
        cleaned = " ".join(original.strip().split())
        if not cleaned:
            return NormalizedText(original=original, normalized="", tokens=())

        lowered = cleaned.lower()
        for pattern, replacement in _CONTRACTIONS:
            lowered = pattern.sub(replacement, lowered)

        for pattern, replacement in _TRANSLITERATION_MAP:
            lowered = pattern.sub(replacement, lowered)

        lowered = _POLITE_PREFIX_RE.sub("", lowered).strip()
        lowered = re.sub(r"\s+please$", "", lowered, flags=re.I).strip()
        lowered = lowered.strip(" \t\r\n.,!?;:\"'")

        for pattern, replacement in _SPLIT_ENTITY_REPAIRS:
            lowered = pattern.sub(replacement, lowered)

        lowered = " ".join(lowered.split())
        tokens = tuple(lowered.split()) if lowered else ()
        return NormalizedText(original=original, normalized=lowered, tokens=tokens)
