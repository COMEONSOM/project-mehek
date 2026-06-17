from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from services.memory.chroma_store import ChromaStore
from services.memory.memory_extractor import ExtractionResult, MemoryExtractor, MemoryFact
from services.memory.profile_memory import ProfileMemory

logger = logging.getLogger(__name__)

_PROFILE_ONLY_CATEGORIES = frozenset({"profile"})

_W_OVERLAP = 1.8
_W_CATEGORY = 0.9
_W_CONFIDENCE = 0.8
_W_VECTOR = 0.7
_W_RECENCY = 0.3

_CATEGORY_BOOST: Dict[str, float] = {
    "profile": 1.00,
    "preference": 0.85,
    "project": 0.75,
    "note": 0.65,
    "goal": 0.70,
    "dislike": 0.80,
}


class MemoryManager:
    """
    High-level memory interface for Mehek.

    Responsibilities:
    - update structured profile memory (authoritative, locked, correctable)
    - store non-profile memory facts in ChromaDB
    - rank retrieved memories by relevance
    - return a prompt-friendly memory context string
    """

    def __init__(
        self,
        store: Optional[ChromaStore] = None,
        extractor: Optional[MemoryExtractor] = None,
        profile_memory: Optional[ProfileMemory] = None,
    ) -> None:
        self.store = store or ChromaStore()
        self.extractor = extractor or MemoryExtractor()
        self.profile_memory = profile_memory or ProfileMemory()

    # ------------------------------------------------------------------ #
    # Core observe / recall / context                                    #
    # ------------------------------------------------------------------ #

    def observe(
        self,
        text: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """
        Observe a user utterance and persist the extracted memory facts.
        """
        metadata = metadata or {}
        text = (text or "").strip()
        if not text:
            return []

        source = str(metadata.get("source", "observe"))
        result = self.extractor.extract(text, source=source)

        if result.profile_updates:
            self.profile_memory.update(
                result.profile_updates,
                force=result.is_correction,
                source=source,
            )
            if result.is_correction:
                logger.info(
                    "MemoryManager.observe: correction path triggered for keys=%s",
                    list(result.profile_updates.keys()),
                )

        saved_ids: List[str] = []
        for fact in result.chroma_memories:
            if fact.category in _PROFILE_ONLY_CATEGORIES:
                continue

            fact_metadata = fact.to_metadata()
            fact_metadata["observed_at"] = self._now_iso()
            fact_metadata["source"] = source

            for key, value in metadata.items():
                if value is None:
                    continue
                fact_metadata[key] = (
                    value if isinstance(value, (str, int, float, bool)) else str(value)
                )

            doc_id = self.store.add_memory(
                fact.text,
                category=fact.category,
                metadata=fact_metadata,
            )
            if doc_id:
                saved_ids.append(doc_id)

        return saved_ids

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return ranked memories from long-term ChromaDB storage.
        """
        query = (query or "").strip()
        if not query:
            return self.store.list_recent(limit=limit, category=category)

        raw_results = self.store.search(
            query,
            limit=limit * 4,
            category=category,
        )
        return self._rank_results(query, raw_results, limit=limit)

    def build_context(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> str:
        """
        Build a prompt-friendly memory context block.
        """
        sections: List[str] = []

        profile_context = self.profile_memory.to_context()
        if profile_context:
            sections.append(profile_context)

        memories = self.recall(query, limit=limit)
        if memories:
            profile_values = {
                str(v).strip().lower()
                for v in self.profile_memory.get().values()
                if v is not None
            }

            memory_lines: List[str] = []
            for item in memories:
                item_metadata = item.get("metadata", {}) or {}
                category = str(item_metadata.get("category", "general"))
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                if self._text_dominated_by_profile(text, profile_values):
                    continue
                memory_lines.append(f"- [{category}] {text}")

            if memory_lines:
                sections.append("Relevant memories:\n" + "\n".join(memory_lines))

        return "\n\n".join(sections).strip()

    # ------------------------------------------------------------------ #
    # Accessors                                                          #
    # ------------------------------------------------------------------ #

    def get_profile(self) -> Dict[str, Any]:
        return self.profile_memory.get()

    def get_profile_context(self) -> str:
        return self.profile_memory.to_context()

    def clear_all(self) -> None:
        """Clear profile and vector memory. Logs a warning — this is irreversible."""
        logger.warning(
            "MemoryManager.clear_all: permanently clearing profile memory and ChromaDB store."
        )
        self.profile_memory.clear()
        self.store.clear()

    # ------------------------------------------------------------------ #
    # Ranking                                                            #
    # ------------------------------------------------------------------ #

    def _rank_results(
        self,
        query: str,
        results: Sequence[Dict[str, Any]],
        *,
        limit: int,
    ) -> List[Dict[str, Any]]:
        query_tokens = self._tokenize(query)
        ranked: List[Tuple[float, Dict[str, Any]]] = []

        for item in results:
            score = self._score_result(query, query_tokens, item)
            ranked.append((score, item))

        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[:limit]]

    def _score_result(
        self,
        query: str,
        query_tokens: set[str],
        item: Dict[str, Any],
    ) -> float:
        text = str(item.get("text", "")).strip()
        metadata = item.get("metadata", {}) or {}

        item_tokens = self._tokenize(text)
        overlap = len(query_tokens & item_tokens)
        overlap_score = overlap / max(len(query_tokens), 1)

        category = str(metadata.get("category", "general")).lower()
        category_boost = _CATEGORY_BOOST.get(category, 0.55)

        confidence = self._safe_float(metadata.get("confidence"), default=0.75)
        confidence_score = min(max(confidence, 0.0), 1.0)

        distance = item.get("distance") or item.get("score")
        vector_score = self._vector_score(distance)

        recency_score = self._recency_score(
            metadata.get("observed_at") or metadata.get("created_at")
        )

        profile_bonus = self._profile_match_bonus(query, text)

        return (
            _W_OVERLAP * overlap_score
            + _W_CATEGORY * category_boost
            + _W_CONFIDENCE * confidence_score
            + _W_VECTOR * vector_score
            + _W_RECENCY * recency_score
            + profile_bonus
        )

    def _profile_match_bonus(self, query: str, text: str) -> float:
        """
        Small bonus when query and result text both reference an authoritative profile fact.
        """
        profile = self.get_profile()
        if not profile:
            return 0.0

        query_l = query.lower()
        text_l = text.lower()
        bonus = 0.0

        def _check(value: Any, q_weight: float, t_weight: float) -> float:
            v = str(value).strip().lower()
            if not v:
                return 0.0
            in_q = v in query_l
            in_t = v in text_l
            if in_q and in_t:
                return q_weight
            if in_t:
                return t_weight
            return 0.0

        bonus += _check(profile.get("name", ""), 0.25, 0.10)
        bonus += _check(profile.get("nickname", ""), 0.20, 0.08)
        bonus += _check(profile.get("preferred_pronunciation", ""), 0.00, 0.10)
        bonus += _check(profile.get("favorite_color", ""), 0.10, 0.05)
        bonus += _check(profile.get("location", ""), 0.10, 0.05)

        projects = profile.get("projects", [])
        if isinstance(projects, list):
            for project in projects:
                bonus += _check(project, 0.20, 0.10)
        elif projects:
            bonus += _check(projects, 0.20, 0.10)

        return bonus

    # ------------------------------------------------------------------ #
    # Filtering helpers                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _text_dominated_by_profile(text: str, profile_values: set[str]) -> bool:
        text_l = text.strip().lower()
        for val in profile_values:
            if not val or len(val) < 3:
                continue
            if val in text_l and len(text_l) < len(val) + 30:
                return True
        return False

    # ------------------------------------------------------------------ #
    # Static utilities                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9']+", text.lower())
        return {t for t in tokens if len(t) > 1}

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return default

    @staticmethod
    def _vector_score(distance: Any) -> float:
        try:
            if distance is None:
                return 0.0
            d = float(distance)
            if math.isnan(d) or math.isinf(d):
                return 0.0
            return 1.0 / (1.0 + max(d, 0.0))
        except Exception:
            return 0.0

    @staticmethod
    def _recency_score(value: Any) -> float:
        if not value:
            return 0.0
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_seconds = max(
                0.0,
                (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds(),
            )
            days = age_seconds / 86400.0
            return 1.0 / (1.0 + days)
        except Exception:
            return 0.0

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
