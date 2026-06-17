from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def _clean_value(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" \t\n\r'\".,!?;:")


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "value"


@dataclass
class MemoryFact:
    text: str
    category: str = "general"
    key: Optional[str] = None
    value: Optional[str] = None
    confidence: float = 0.75
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_metadata(self) -> Dict[str, str]:
        data = dict(self.metadata)
        data["category"] = self.category
        data["confidence"] = f"{self.confidence:.2f}"
        if self.key is not None:
            data["key"] = self.key
        if self.value is not None:
            data["value"] = self.value
        return data


class MemoryExtractor:
    """
    Heuristic memory extractor for short user facts and preferences.
    It is intentionally simple and fast, so it works well with local speech
    transcription that is not always perfect.
    """

    def extract(self, text: str) -> List[MemoryFact]:
        source = re.sub(r"\s+", " ", text).strip()
        if not source:
            return []

        facts: List[MemoryFact] = []

        def add_fact(
            fact_text: str,
            category: str,
            *,
            key: Optional[str] = None,
            value: Optional[str] = None,
            confidence: float = 0.75,
        ) -> None:
            facts.append(
                MemoryFact(
                    text=fact_text,
                    category=category,
                    key=key,
                    value=value,
                    confidence=confidence,
                    metadata={"source_text": source},
                )
            )

        # Personal identity
        match = re.search(
            r"\b(?:my\s+)?name is\s+(?P<value>.+?)(?:[.!?]|$)",
            source,
            flags=re.IGNORECASE,
        )
        if match:
            value = _clean_value(match.group("value"))
            if value:
                add_fact(
                    fact_text=f"User name is {value}",
                    category="profile",
                    key="name",
                    value=value,
                    confidence=0.99,
                )

        match = re.search(
            r"\bcall me\s+(?P<value>.+?)(?:[.!?]|$)",
            source,
            flags=re.IGNORECASE,
        )
        if match:
            value = _clean_value(match.group("value"))
            if value:
                add_fact(
                    fact_text=f"User name is {value}",
                    category="profile",
                    key="name",
                    value=value,
                    confidence=0.96,
                )

        # Preferences
        for match in re.finditer(
            r"\b(?:my\s+)?favorite (?P<key>[a-z][\w\s-]{0,32}?) is\s+(?P<value>.+?)(?:[.!?]|$)",
            source,
            flags=re.IGNORECASE,
        ):
            key_text = _clean_value(match.group("key"))
            value = _clean_value(match.group("value"))
            if key_text and value:
                key = f"favorite_{_slugify(key_text)}"
                add_fact(
                    fact_text=f"User favorite {key_text} is {value}",
                    category="preference",
                    key=key,
                    value=value,
                    confidence=0.95,
                )

        match = re.search(
            r"\bi\s+like\s+(?P<value>.+?)(?:[.!?]|$)",
            source,
            flags=re.IGNORECASE,
        )
        if match:
            value = _clean_value(match.group("value"))
            if value:
                add_fact(
                    fact_text=f"User likes {value}",
                    category="preference",
                    key="likes",
                    value=value,
                    confidence=0.82,
                )

        match = re.search(
            r"\bi\s+love\s+(?P<value>.+?)(?:[.!?]|$)",
            source,
            flags=re.IGNORECASE,
        )
        if match:
            value = _clean_value(match.group("value"))
            if value:
                add_fact(
                    fact_text=f"User loves {value}",
                    category="preference",
                    key="loves",
                    value=value,
                    confidence=0.82,
                )

        match = re.search(
            r"\bi\s+prefer\s+(?P<value>.+?)(?:[.!?]|$)",
            source,
            flags=re.IGNORECASE,
        )
        if match:
            value = _clean_value(match.group("value"))
            if value:
                add_fact(
                    fact_text=f"User prefers {value}",
                    category="preference",
                    key="prefers",
                    value=value,
                    confidence=0.84,
                )

        # Projects / work
        for pattern, category, template, confidence in [
            (
                r"\bi(?:'m| am)\s+working on\s+(?P<value>.+?)(?:[.!?]|$)",
                "project",
                "User is working on {value}",
                0.90,
            ),
            (
                r"\bi(?:'m| am)\s+building\s+(?P<value>.+?)(?:[.!?]|$)",
                "project",
                "User is building {value}",
                0.90,
            ),
            (
                r"\bi(?:'m| am)\s+creating\s+(?P<value>.+?)(?:[.!?]|$)",
                "project",
                "User is creating {value}",
                0.88,
            ),
        ]:
            match = re.search(pattern, source, flags=re.IGNORECASE)
            if match:
                value = _clean_value(match.group("value"))
                if value:
                    add_fact(
                        fact_text=template.format(value=value),
                        category=category,
                        key="project",
                        value=value,
                        confidence=confidence,
                    )

        # Explicit "remember that" notes. Only store if nothing else was extracted.
        if not facts and (
            "remember that" in source.lower() or "remember this" in source.lower()
        ):
            add_fact(
                fact_text=source,
                category="note",
                key="note",
                value=source,
                confidence=0.70,
            )

        return self._dedupe(facts)

    @staticmethod
    def _dedupe(facts: List[MemoryFact]) -> List[MemoryFact]:
        seen: set[tuple[str, str, str]] = set()
        unique: List[MemoryFact] = []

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