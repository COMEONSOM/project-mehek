from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MemoryFact:
    text: str
    category: str = "general"
    key: str | None = None
    value: str | None = None
    confidence: float = 0.75
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        data = dict(self.metadata)
        data["category"] = self.category
        data["confidence"] = f"{self.confidence:.2f}"
        if self.key is not None:
            data["key"] = self.key
        if self.value is not None:
            data["value"] = self.value
        return data


@dataclass
class ExtractionResult:
    profile_updates: dict[str, Any] = field(default_factory=dict)
    chroma_memories: list[MemoryFact] = field(default_factory=list)
    is_correction: bool = False


_CHROMA_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bi (?:really )?(?:like|love|enjoy|prefer) (?P<val>[^.!?\n]{3,120})", re.I), "preference"),
    (re.compile(r"\bi (?:hate|dislike|don'?t like|can'?t stand) (?P<val>[^.!?\n]{3,120})", re.I), "dislike"),
    (re.compile(r"\bi(?:'?m| am) (?:working on|building|making|creating) (?P<val>[^.!?\n]{3,120})", re.I), "project"),
    (re.compile(r"\bi (?:want|need|plan) to (?P<val>[^.!?\n]{3,120})", re.I), "goal"),
    (re.compile(r"\bremember (?:that )?(?P<val>[^.!?\n]{5,160})", re.I), "note"),
    (re.compile(r"\bnote[:\s]+(?P<val>[^.!?\n]{5,160})", re.I), "note"),
]

_CORRECTION_HINTS = re.compile(
    r"\b(actually|no\b|i mean|sorry|correction|rather|not\s+that|instead|correct\s+spelling|not\s+[a-z]{2,})\b",
    re.I,
)

_FULL_NAME_PATTERNS = [
    re.compile(r"\bmy\s+(?:full\s+)?name\s+is\s+(?!not\b)(?P<val>[^.!?\n]{2,80})", re.I),
    re.compile(r"\bi'?m\s+(?!not\b)(?P<val>[^.!?\n]{2,80})", re.I),
    re.compile(r"\bi\s+am\s+(?!not\b)(?P<val>[^.!?\n]{2,80})", re.I),
]

_NICKNAME_PATTERNS = [
    re.compile(r"\b(?:you\s+can\s+)?call\s+me\s+(?P<val>[^.!?\n]{2,50})", re.I),
    re.compile(r"\bmy\s+(?:nickname|preferred\s+name)\s+is\s+(?P<val>[^.!?\n]{2,50})", re.I),
]

_PRONUNCIATION_PATTERNS = [
    re.compile(r"\b(?:the\s+)?correct\s+spelling\s+is\s+(?P<val>[^.!?\n]{2,80})", re.I),
    re.compile(r"\bpronounce(?: it)?\s+(?P<val>[^.!?\n]{2,80})", re.I),
    re.compile(r"\bspelled\s+(?P<val>[^.!?\n]{2,80})", re.I),
]

_SENSITIVE_VALUE_RE = re.compile(
    r"(gsk_[A-Za-z0-9_]+|AIza[A-Za-z0-9_\-]+|sk-[A-Za-z0-9_\-]+|password\s*[:=]?\s*\S+|api[_\s]?key)",
    re.I,
)

_EDUCATION_RE = re.compile(
    r"\bi\s+(?:am\s+)?(?:currently\s+)?(?:pursuing|studying|doing)\s+(?P<deg>[^.!?\n]{2,50}?)(?:\s+(?:in|at|from)\s+(?P<inst>[^.!?\n]{2,70}))?(?:[.!?]|$)",
    re.I,
)

_NAME_BLACKLIST = {
    "feeling",
    "distressed",
    "tired",
    "sad",
    "happy",
    "busy",
    "working",
    "doing",
    "fine",
    "good",
    "bad",
    "okay",
    "ok",
    "ready",
    "here",
    "there",
    "listening",
    "sleepy",
    "angry",
    "mad",
    "stressed",
    "confused",
    "hungry",
    "sick",
    "annoyed",
    "upset",
    "alone",
}


class MemoryExtractor:
    """Stateless extractor that returns profile updates and episodic memories."""

    def extract(self, text: str, source: str = "voice") -> ExtractionResult:
        text = (text or "").strip()
        result = ExtractionResult()

        if not text:
            return result

        lower = text.lower()
        result.is_correction = bool(_CORRECTION_HINTS.search(lower))
        result.profile_updates = self._extract_profile_updates(text)
        result.chroma_memories = self.extract_memory_facts(text, source=source)
        return result

    # ------------------------------------------------------------------ #
    # Compatibility helpers                                              #
    # ------------------------------------------------------------------ #

    def extract_profile_updates(self, text: str) -> tuple[dict[str, Any], bool]:
        result = self.extract(text)
        return result.profile_updates, result.is_correction

    def extract_memory_facts(self, text: str, source: str = "voice") -> list[MemoryFact]:
        text = (text or "").strip()
        if not text:
            return []

        facts: list[MemoryFact] = []
        lower = text.lower()

        for pattern, category in _CHROMA_PATTERNS:
            for match in pattern.finditer(text):
                val = self._clean_value(match.group("val"))
                if len(val) < 3:
                    continue

                facts.append(
                    MemoryFact(
                        text=self._build_memory_text(category, val),
                        category=category,
                        key=category if category != "note" else "note",
                        value=val,
                        confidence=self._category_confidence(category),
                        metadata={
                            "source": source,
                            "source_text": text,
                            "raw_value": val,
                        },
                    )
                )
                logger.debug("Extracted %s memory: %r", category, val)

        return self._dedupe(facts)

    def extract_chroma_memories(self, text: str, source: str = "voice") -> list[MemoryFact]:
        return self.extract_memory_facts(text, source=source)

    # ------------------------------------------------------------------ #
    # Internal extraction                                                #
    # ------------------------------------------------------------------ #

    def _extract_profile_updates(self, text: str) -> dict[str, Any]:
        if _SENSITIVE_VALUE_RE.search(text):
            return {}
        updates: dict[str, Any] = {}

        # Extract full name (strip trailing ', not <old>' or 'instead of <old>')
        for pattern in _FULL_NAME_PATTERNS:
            for m in pattern.finditer(text):
                raw_val = m.group("val")
                raw_val = re.split(r",?\s+\b(?:not|instead\s+of)\b", raw_val, maxsplit=1, flags=re.I)[0]
                cleaned = self._clean_value(raw_val)
                if self._looks_like_name(cleaned):
                    updates["name"] = cleaned
                    break
            if "name" in updates:
                break

        # Extract preferred name / nickname independently
        nick_val = self._first_match(_NICKNAME_PATTERNS, text)
        if nick_val:
            nick_val = re.split(r",?\s+\b(?:not|instead\s+of)\b", nick_val, maxsplit=1, flags=re.I)[0]
            cleaned_nick = self._clean_value(nick_val)
            if self._looks_like_name(cleaned_nick):
                updates["nickname"] = cleaned_nick

        pron_val = self._first_match(_PRONUNCIATION_PATTERNS, text)
        if pron_val:
            cleaned = self._clean_value(pron_val)
            if cleaned:
                updates["preferred_spelling"] = cleaned

        color = self._match_simple_color(text)
        if color:
            updates["favorite_color"] = color

        location = self._match_location(text)
        if location:
            updates["location"] = location

        edu = _EDUCATION_RE.search(text)
        if edu:
            deg = self._clean_value(edu.group("deg") or "")
            inst = self._clean_value(edu.group("inst") or "")
            if deg:
                updates["education_status"] = f"Currently pursuing {deg}"
            if inst:
                updates["institution"] = inst

        return {k: v for k, v in updates.items() if v}

    @staticmethod
    def _first_match(patterns: list[re.Pattern[str]], text: str) -> str:
        for pattern in patterns:
            m = pattern.search(text)
            if m:
                return m.group("val").strip(" .,!?\"'")
        return ""

    @staticmethod
    def _clean_value(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip(" \t\n\r'\".,!?;:")

    @staticmethod
    def _match_simple_color(text: str) -> str:
        m = re.search(r"\bmy favorite color is (?P<val>[a-zA-Z- ]{3,30})", text, re.I)
        if m:
            return m.group("val").strip(" .,!?\"'")
        m = re.search(r"\bmy favourite colour is (?P<val>[a-zA-Z- ]{3,30})", text, re.I)
        if m:
            return m.group("val").strip(" .,!?\"'")
        return ""

    @staticmethod
    def _match_location(text: str) -> str:
        m = re.search(r"\bi live in (?P<val>[^.!?\n]{2,80})", text, re.I)
        if m:
            return m.group("val").strip(" .,!?\"'")
        m = re.search(r"\bfrom (?P<val>[^.!?\n]{2,80})", text, re.I)
        if m:
            return m.group("val").strip(" .,!?\"'")
        return ""

    @staticmethod
    def _looks_like_name(value: str) -> bool:
        cleaned = re.sub(r"\s+", " ", value).strip()
        if not cleaned:
            return False

        words = cleaned.split()
        if not 1 <= len(words) <= 4:
            return False

        normalized_words = {w.lower().strip(".,!?;:") for w in words}
        if normalized_words & _NAME_BLACKLIST:
            return False

        if any(char.isdigit() for char in cleaned):
            return False

        if re.search(
            r"\b(feeling|distressed|tired|sad|happy|busy|working|doing|fine|good|bad|okay|ok|ready|here|there|listening|sleepy|angry|mad|stressed|confused|hungry|sick|annoyed|upset)\b",
            cleaned,
            re.I,
        ):
            return False

        return True

    @staticmethod
    def _build_memory_text(category: str, val: str) -> str:
        templates = {
            "preference": f"User likes or prefers: {val}",
            "dislike": f"User dislikes: {val}",
            "project": f"User is working on: {val}",
            "goal": f"User wants to: {val}",
            "note": f"Note: {val}",
        }
        return templates.get(category, f"{category}: {val}")

    @staticmethod
    def _category_confidence(category: str) -> float:
        return {
            "preference": 0.85,
            "dislike": 0.82,
            "project": 0.90,
            "goal": 0.88,
            "note": 0.70,
        }.get(category, 0.75)

    @staticmethod
    def _dedupe(facts: list[MemoryFact]) -> list[MemoryFact]:
        seen: set[tuple[str, str, str]] = set()
        unique: list[MemoryFact] = []

        for fact in facts:
            key = (
                fact.category.strip().lower(),
                (fact.key or "").strip().lower(),
                (fact.value or fact.text).strip().lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(fact)

        return unique
