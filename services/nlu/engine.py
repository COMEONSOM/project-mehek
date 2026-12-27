# services/nlu/engine.py
"""
Deterministic Command Understanding Engine.

Pipeline:
1. Text Normalization (case, whitespace, contractions, Bengali-English translit)
2. Contextual Follow-Up Detection ('Open in Bing', 'Use Edge instead', 'Use Work profile')
3. Structured Intent & Modifier Extraction (action, target, browser, search_provider, profile, folder)
4. Multi-Algorithm Fuzzy Entity Matching + Margin/Confidence Evaluation
5. Decision: execute | clarify | fallback_ai
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from services.nlu.context import ConversationContextManager
from services.nlu.fuzzy import FuzzyCandidate, FuzzyMatcher
from services.nlu.normalizer import TextNormalizer
from services.nlu.registry import EntityRegistry

_PROFILE_MOD_RE = re.compile(
    r"\b(?:using|with|in)\s+(?:my\s+)?(?P<profile>[a-z0-9 _-]{2,30}?)\s+(?:profile|account)\b",
    re.I,
)
_SEARCH_PROVIDER_MOD_RE = re.compile(
    r"\b(?:in|on|via|using|with)\s+(?P<provider>google|bing|duckduckgo|ddg)\b",
    re.I,
)
_BROWSER_MOD_RE = re.compile(
    r"\b(?:in|on|via|using|with)\s+(?:microsoft\s+)?(?P<browser>chrome|edge|firefox)\b",
    re.I,
)

# Contextual follow-up patterns (when no new target entity is named)
_CTX_OPEN_IN_PROVIDER_RE = re.compile(
    r"^(?:open|search)(?:\s+it|\s+that)?\s+(?:in|on|via|using|with)\s+(?P<provider>[a-z0-9 ]+)$",
    re.I,
)
_CTX_ACTUALLY_PROVIDER_RE = re.compile(
    r"^(?:actually\s+)?(?:use|switch\s+to)\s+(?P<provider>google|bing|duckduckgo|ddg)(?:\s+instead)?$",
    re.I,
)
_CTX_USE_BROWSER_RE = re.compile(
    r"^(?:actually\s+)?use\s+(?:microsoft\s+)?(?P<browser>chrome|edge|firefox)(?:\s+instead)?$",
    re.I,
)
_CTX_USE_PROFILE_RE = re.compile(
    r"^(?:actually\s+)?use\s+(?:my\s+)?(?P<profile>[a-z0-9 _-]{2,30}?)\s+(?:profile|account)(?:\s+instead)?$",
    re.I,
)
_CTX_FOLDER_ONLY_RE = re.compile(
    r"^(?:only\s+search\s+(?:in\s+)?|search\s+only\s+(?:in\s+)?)(?P<folder>downloads|documents|desktop|pictures)$",
    re.I,
)

# Direct search extraction: "search [provider] for <query>" or "search <query> in [provider]"
_SEARCH_FOR_RE = re.compile(
    r"^search(?:\s+(?P<provider>google|bing|duckduckgo|youtube))?\s+(?:for\s+)?(?P<query>.+)$",
    re.I,
)
_SEARCH_IN_RE = re.compile(
    r"^search\s+(?:for\s+)?(?P<query>.+?)\s+(?:in|on)\s+(?P<provider>google|bing|duckduckgo|youtube)$",
    re.I,
)

# Open/Launch/Start verb prefix
_OPEN_VERB_RE = re.compile(r"^(?:open|launch|start|go\s+to|run)\s+(?P<rest>.+)$", re.I)

# Destructive/sensitive keywords that must never auto-execute from fuzzy guesses
_SENSITIVE_KEYWORDS_RE = re.compile(
    r"\b(delete|remove|erase|format|uninstall|registry|admin|sudo|pay|purchase|send\s+message|transfer)\b",
    re.I,
)


@dataclass
class StructuredIntent:
    action: str  # open | search | find_pdfs | find_documents | run_diagnostic | ...
    target: str
    target_category: str = ""
    browser: Optional[str] = None
    search_provider: Optional[str] = None
    profile: Optional[str] = None
    folder: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UnderstandingResult:
    decision: str  # "execute" | "clarify" | "fallback_ai"
    original_input: str
    normalized_input: str
    intent: Optional[StructuredIntent] = None
    confidence: float = 0.0
    matched_entity: str = ""
    matched_alias: str = ""
    context_used: bool = False
    parsing_latency_ms: float = 0.0
    clarification_message: str = ""
    candidates: List[FuzzyCandidate] = field(default_factory=list)


class CommandUnderstandingEngine:
    """
    Deterministic + Fuzzy + Contextual Command Understanding Engine.
    Runs locally with zero AI/API calls.
    """

    def __init__(
        self,
        *,
        registry: Optional[EntityRegistry] = None,
        normalizer: Optional[TextNormalizer] = None,
        fuzzy: Optional[FuzzyMatcher] = None,
        context_manager: Optional[ConversationContextManager] = None,
    ) -> None:
        self.registry = registry or EntityRegistry()
        self.normalizer = normalizer or TextNormalizer()
        self.fuzzy = fuzzy or FuzzyMatcher()
        self.context_manager = context_manager or ConversationContextManager()

    def parse(self, text: str) -> UnderstandingResult:
        t0 = time.perf_counter()
        norm = self.normalizer.normalize(text)
        cleaned = norm.normalized
        if not cleaned:
            return UnderstandingResult(
                decision="fallback_ai",
                original_input=norm.original,
                normalized_input="",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Never auto-authorize destructive/sensitive operations via fuzzy matching
        if _SENSITIVE_KEYWORDS_RE.search(cleaned):
            return UnderstandingResult(
                decision="fallback_ai",
                original_input=norm.original,
                normalized_input=cleaned,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Contextual follow-up composition (before standalone parsing)
        ctx_result = self._try_contextual_composition(norm.original, cleaned, t0)
        if ctx_result is not None:
            return ctx_result

        # Extract global modifiers (profile, browser, search_provider)
        working, profile, browser, search_provider = self._extract_modifiers(cleaned)

        # 2. Search intent ("search [provider] for <query>" / "search <query> in [provider]")
        m_search = _SEARCH_IN_RE.match(working) or _SEARCH_FOR_RE.match(working)
        if m_search:
            provider = (m_search.groupdict().get("provider") or search_provider or "google").lower()
            query = m_search.group("query").strip(" \"'")
            # Guard: don't intercept "search my documents" or "search my pdf files"
            if query and not re.match(r"^(?:my\s+)?(?:documents|pdf\s+files|recent\s+pdfs)$", query, re.I):
                intent = StructuredIntent(
                    action="search",
                    target=query,
                    target_category="query",
                    browser=browser or "chrome",
                    search_provider=provider,
                    profile=profile,
                )
                return UnderstandingResult(
                    decision="execute",
                    original_input=norm.original,
                    normalized_input=cleaned,
                    intent=intent,
                    confidence=1.0,
                    matched_entity=provider,
                    matched_alias=provider,
                    parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 3. Open/launch/start or bare entity ("open whatspp", "whatsapp open" from "whatsapp kholo")
        candidate_str = working
        m_open = _OPEN_VERB_RE.match(working)
        has_open_verb = bool(m_open)
        if m_open:
            candidate_str = m_open.group("rest").strip()
        elif working.endswith(" open"):
            candidate_str = working[: -len(" open")].strip()
            has_open_verb = True

        # Avoid matching multi-clause/question sentences as a single entity
        if len(candidate_str.split()) <= 4 and "?" not in norm.original:
            alias_map = self.registry.alias_map()
            fuzzy_res = self.fuzzy.match(candidate_str, alias_map)
            if fuzzy_res.best is not None:
                ent = self.registry.get(fuzzy_res.best.entity)
                if fuzzy_res.confidence_level == "high" and ent is not None:
                    # If user said "Open WhatsApp in Bing", treat as searching/opening via Bing
                    action = "search" if (search_provider and ent.category == "website") else "open"
                    intent = StructuredIntent(
                        action=action,
                        target=ent.entity_id,
                        target_category=ent.category,
                        browser=browser or ("edge" if ent.entity_id == "edge" else "chrome"),
                        search_provider=search_provider,
                        profile=profile,
                        folder=ent.entity_id if ent.category == "folder" else None,
                    )
                    return UnderstandingResult(
                        decision="execute",
                        original_input=norm.original,
                        normalized_input=cleaned,
                        intent=intent,
                        confidence=fuzzy_res.best.score,
                        matched_entity=ent.entity_id,
                        matched_alias=fuzzy_res.best.matched_alias,
                        parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        candidates=fuzzy_res.candidates,
                    )
                if fuzzy_res.confidence_level == "medium" and (has_open_verb or len(candidate_str) >= 4):
                    top_names = ", ".join(c.entity for c in fuzzy_res.candidates[:3])
                    return UnderstandingResult(
                        decision="clarify",
                        original_input=norm.original,
                        normalized_input=cleaned,
                        confidence=fuzzy_res.best.score,
                        matched_entity=fuzzy_res.best.entity,
                        matched_alias=fuzzy_res.best.matched_alias,
                        clarification_message=f"Did you mean one of: {top_names}?",
                        candidates=fuzzy_res.candidates,
                        parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

        return UnderstandingResult(
            decision="fallback_ai",
            original_input=norm.original,
            normalized_input=cleaned,
            parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _try_contextual_composition(
        self,
        original: str,
        cleaned: str,
        t0: float,
    ) -> Optional[UnderstandingResult]:
        ctx = self.context_manager.get()
        if ctx is None:
            return None

        # 1. "Open in Bing" / "Search in Bing"
        m_prov = _CTX_OPEN_IN_PROVIDER_RE.match(cleaned) or _CTX_ACTUALLY_PROVIDER_RE.match(cleaned)
        if m_prov and ctx.last_target:
            raw_prov = m_prov.group("provider").strip().lower()
            prov_match = self.fuzzy.match(
                raw_prov,
                self.registry.alias_map(categories={"search_provider"}),
            )
            if prov_match.best and prov_match.confidence_level == "high":
                intent = StructuredIntent(
                    action="search",
                    target=ctx.last_target,
                    target_category=ctx.last_target_category,
                    browser=ctx.last_browser or "chrome",
                    search_provider=prov_match.best.entity,
                    profile=ctx.last_profile,
                )
                return UnderstandingResult(
                    decision="execute",
                    original_input=original,
                    normalized_input=cleaned,
                    intent=intent,
                    confidence=prov_match.best.score,
                    matched_entity=ctx.last_target,
                    context_used=True,
                    parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 2. "Use Edge instead" / "Use Chrome"
        m_br = _CTX_USE_BROWSER_RE.match(cleaned)
        if m_br and ctx.last_target:
            browser = m_br.group("browser").strip().lower()
            intent = StructuredIntent(
                action=ctx.last_action or "open",
                target=ctx.last_target,
                target_category=ctx.last_target_category,
                browser=browser,
                search_provider=ctx.last_search_provider,
                profile=ctx.last_profile,
            )
            return UnderstandingResult(
                decision="execute",
                original_input=original,
                normalized_input=cleaned,
                intent=intent,
                confidence=1.0,
                matched_entity=ctx.last_target,
                context_used=True,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 3. "Use my Work profile" / "Use my Personal account"
        m_prof = _CTX_USE_PROFILE_RE.match(cleaned)
        if m_prof and ctx.last_target:
            profile = m_prof.group("profile").strip()
            intent = StructuredIntent(
                action=ctx.last_action or "open",
                target=ctx.last_target,
                target_category=ctx.last_target_category,
                browser="chrome",
                search_provider=ctx.last_search_provider,
                profile=profile,
            )
            return UnderstandingResult(
                decision="execute",
                original_input=original,
                normalized_input=cleaned,
                intent=intent,
                confidence=1.0,
                matched_entity=ctx.last_target,
                context_used=True,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 4. "Only search in Downloads" / "Search only Downloads"
        m_folder = _CTX_FOLDER_ONLY_RE.match(cleaned)
        if m_folder and ctx.last_action in {"search_pdfs", "search_documents"}:
            folder = m_folder.group("folder").strip().lower()
            params = dict(ctx.parameters)
            params["folder"] = folder
            intent = StructuredIntent(
                action=ctx.last_action,
                target=ctx.last_target,
                target_category=ctx.last_target_category,
                folder=folder,
                parameters=params,
            )
            return UnderstandingResult(
                decision="execute",
                original_input=original,
                normalized_input=cleaned,
                intent=intent,
                confidence=1.0,
                matched_entity=ctx.last_action,
                context_used=True,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return None

    @staticmethod
    def _extract_modifiers(text: str) -> tuple[str, Optional[str], Optional[str], Optional[str]]:
        working = text
        profile: Optional[str] = None
        browser: Optional[str] = None
        search_provider: Optional[str] = None

        m_prof = _PROFILE_MOD_RE.search(working)
        if m_prof:
            profile = m_prof.group("profile").strip()
            working = (working[: m_prof.start()] + " " + working[m_prof.end() :]).strip()

        m_prov = _SEARCH_PROVIDER_MOD_RE.search(working)
        if m_prov:
            raw_p = m_prov.group("provider").strip().lower()
            search_provider = "duckduckgo" if raw_p == "ddg" else raw_p
            working = (working[: m_prov.start()] + " " + working[m_prov.end() :]).strip()

        m_br = _BROWSER_MOD_RE.search(working)
        if m_br:
            browser = m_br.group("browser").strip().lower()
            working = (working[: m_br.start()] + " " + working[m_br.end() :]).strip()

        working = " ".join(working.split())
        return working, profile, browser, search_provider
