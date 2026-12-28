# services/nlu/fuzzy.py
"""
Deterministic Multi-Algorithm Fuzzy Entity Matcher.

Combines Damerau-Levenshtein, Jaro-Winkler, Character N-gram Dice, Token
Overlap, and Phonetic Consonant-Skeleton similarity with configurable
confidence thresholds and competitor-margin checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class FuzzyCandidate:
    entity: str
    matched_alias: str
    score: float


@dataclass
class FuzzyMatchResult:
    best: FuzzyCandidate | None
    confidence_level: str  # "high" | "medium" | "low"
    margin: float
    candidates: List[FuzzyCandidate] = field(default_factory=list)


class FuzzyMatcher:
    """Fast, pure-Python fuzzy matcher with calibrated confidence thresholds."""

    def __init__(
        self,
        *,
        high_threshold: float = 0.89,
        medium_threshold: float = 0.75,
        min_margin: float = 0.05,
    ) -> None:
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.min_margin = min_margin

    def match(
        self,
        query: str,
        entity_aliases: Dict[str, Sequence[str]],
    ) -> FuzzyMatchResult:
        q = " ".join((query or "").strip().lower().split())
        if not q or not entity_aliases:
            return FuzzyMatchResult(best=None, confidence_level="low", margin=0.0)

        scored: List[FuzzyCandidate] = []
        for entity_id, aliases in entity_aliases.items():
            best_alias = ""
            best_score = 0.0
            for alias in aliases:
                a = " ".join((alias or "").strip().lower().split())
                if not a:
                    continue
                if q == a:
                    best_alias = a
                    best_score = 1.0
                    break
                sim = self.similarity(q, a)
                if sim > best_score:
                    best_score = sim
                    best_alias = a
            if best_alias:
                scored.append(
                    FuzzyCandidate(
                        entity=entity_id,
                        matched_alias=best_alias,
                        score=round(best_score, 4),
                    )
                )

        if not scored:
            return FuzzyMatchResult(best=None, confidence_level="low", margin=0.0)

        scored.sort(key=lambda c: c.score, reverse=True)
        best = scored[0]
        second_score = scored[1].score if len(scored) > 1 else 0.0
        margin = round(best.score - second_score, 4)

        if best.score >= self.high_threshold and (len(scored) == 1 or margin >= self.min_margin or best.score == 1.0):
            level = "high"
        elif best.score >= self.medium_threshold:
            level = "medium"
        else:
            level = "low"

        return FuzzyMatchResult(
            best=best,
            confidence_level=level,
            margin=margin,
            candidates=scored[:5],
        )

    @classmethod
    def similarity(cls, a: str, b: str) -> float:
        if a == b:
            return 1.0
        if not a or not b:
            return 0.0

        dl = cls.damerau_levenshtein_similarity(a, b)
        jw = cls.jaro_winkler_similarity(a, b)
        ng = cls.ngram_similarity(a, b, n=2)
        ph = cls.phonetic_similarity(a, b)

        len_ratio = min(len(a), len(b)) / max(len(a), len(b))
        if " " in a or " " in b:
            tok = cls.token_similarity(a, b)
            raw = 0.35 * dl + 0.25 * jw + 0.20 * ng + 0.10 * tok + 0.10 * ph
        else:
            raw = 0.40 * dl + 0.30 * jw + 0.15 * ng + 0.15 * ph

        if len(a) >= 4 and len(b) >= 4:
            return min(1.0, raw * (0.85 + 0.15 * len_ratio) + (0.04 if dl >= 0.8 else 0.0))
        return raw * len_ratio

    @staticmethod
    def damerau_levenshtein_similarity(s1: str, s2: str) -> float:
        len1, len2 = len(s1), len(s2)
        if len1 == 0 and len2 == 0:
            return 1.0
        d = [[0] * (len2 + 1) for _ in range(len1 + 1)]
        for i in range(len1 + 1):
            d[i][0] = i
        for j in range(len2 + 1):
            d[0][j] = j
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                cost = 0 if s1[i - 1] == s2[j - 1] else 1
                d[i][j] = min(
                    d[i - 1][j] + 1,
                    d[i][j - 1] + 1,
                    d[i - 1][j - 1] + cost,
                )
                if i > 1 and j > 1 and s1[i - 1] == s2[j - 2] and s1[i - 2] == s2[j - 1]:
                    d[i][j] = min(d[i][j], d[i - 2][j - 2] + cost)
        dist = d[len1][len2]
        return 1.0 - (dist / max(len1, len2))

    @staticmethod
    def jaro_winkler_similarity(s1: str, s2: str) -> float:
        if s1 == s2:
            return 1.0
        len1, len2 = len(s1), len(s2)
        if len1 == 0 or len2 == 0:
            return 0.0
        match_dist = max(len1, len2) // 2 - 1
        match_dist = max(0, match_dist)
        s1_matches = [False] * len1
        s2_matches = [False] * len2
        matches = 0
        for i in range(len1):
            start = max(0, i - match_dist)
            end = min(i + match_dist + 1, len2)
            for j in range(start, end):
                if s2_matches[j] or s1[i] != s2[j]:
                    continue
                s1_matches[i] = True
                s2_matches[j] = True
                matches += 1
                break
        if matches == 0:
            return 0.0
        t = 0
        k = 0
        for i in range(len1):
            if not s1_matches[i]:
                continue
            while not s2_matches[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
        jaro = ((matches / len1) + (matches / len2) + ((matches - t / 2.0) / matches)) / 3.0
        prefix = 0
        for i in range(min(4, len1, len2)):
            if s1[i] == s2[i]:
                prefix += 1
            else:
                break
        return jaro + 0.1 * prefix * (1.0 - jaro)

    @staticmethod
    def ngram_similarity(s1: str, s2: str, *, n: int = 2) -> float:
        if len(s1) < n or len(s2) < n:
            return 1.0 if s1 == s2 else 0.0
        g1 = {s1[i : i + n] for i in range(len(s1) - n + 1)}
        g2 = {s2[i : i + n] for i in range(len(s2) - n + 1)}
        if not g1 or not g2:
            return 0.0
        return (2.0 * len(g1 & g2)) / (len(g1) + len(g2))

    @staticmethod
    def token_similarity(s1: str, s2: str) -> float:
        t1 = set(s1.split())
        t2 = set(s2.split())
        if not t1 or not t2:
            return 0.0
        return len(t1 & t2) / len(t1 | t2)

    @classmethod
    def phonetic_similarity(cls, s1: str, s2: str) -> float:
        k1 = cls._consonant_skeleton(s1)
        k2 = cls._consonant_skeleton(s2)
        if not k1 or not k2:
            return 0.0
        return cls.damerau_levenshtein_similarity(k1, k2)

    @staticmethod
    def _consonant_skeleton(s: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]", "", s.lower())
        if not cleaned:
            return ""
        # Collapse double letters and drop interior vowels
        collapsed = re.sub(r"(.)\1+", r"\1", cleaned)
        return collapsed[0] + re.sub(r"[aeiouyhw]", "", collapsed[1:])
