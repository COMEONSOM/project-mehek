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
from services.nlu.conversational import LocalConversationalHandler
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
    r"^(?:actually[,\s]+|no[,\s]+|i\s+said\s+)?(?:use|switch\s+to)?\s*(?P<provider>google|bing|duckduckgo|ddg)(?:\s+instead)?$",
    re.I,
)
_NEGATED_BROWSER_RE = re.compile(
    r"\bnot\s+(?:in\s+)?(?P<neg>chrome|edge|firefox)\b",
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

# Execution inspection, recovery, and window management follow-ups
_INSPECT_LAUNCH_RE = re.compile(
    r"^(?:where\s+did\s+you\s+(?:launch|open|start)\s+(?:it|that)|where\s+is\s+it|which\s+(?:window|path|pid)|did\s+it\s+open)\??$",
    re.I,
)
_RECOVER_LAUNCH_RE = re.compile(
    r"^(?:it\s+did\s+not\s+open|it\s+didn'?t\s+open|nothing\s+opened|it\s+is\s+not\s+open|not\s+visible|try\s+opening\s+it\s+again)\.?$",
    re.I,
)
_MAXIMIZE_WIN_RE = re.compile(
    r"^(?:maximize\s+(?:it|that|the\s+window|window)|make\s+it\s+full\s*screen)\.?$",
    re.I,
)
_BING_SOFTWARE_RE = re.compile(
    r"^(?:use|open|launch|start)?\s*bing\s+(?:software|app|application|program)(?:\s+itself)?\.?$",
    re.I,
)

# Environment-aware Wallpaper, Settings Navigation, and Brightness intents
_WALLPAPER_MANUAL_RE = re.compile(
    r"\b(?:let\s+me\s+choose(?:\s+manually)?|open\s+(?:the\s+)?image\s+picker|choose\s+(?:wallpaper|image)\s+manually)\b",
    re.I,
)
_WALLPAPER_SETTINGS_RE = re.compile(
    r"\b(?:show|open)\s+(?:me\s+)?(?:the\s+)?(?:wallpaper|background|personalization)\s+settings\b",
    re.I,
)
_WALLPAPER_GOAL_RE = re.compile(
    r"\b(?:change|set|find|new|different|update|switch)\b.*\b(?:wallpaper|desktop\s+background)\b|\b(?:wallpaper|desktop\s+background)\b.*\b(?:change|set|find|new|different|update)\b",
    re.I,
)
_BRIGHTNESS_UP_RE = re.compile(
    r"\b(?:make\s+(?:the\s+)?screen\s+brighter|increase\s+(?:screen\s+)?brightness|brightness\s+up|brighter)\b",
    re.I,
)
_BRIGHTNESS_DOWN_RE = re.compile(
    r"\b(?:dim\s+(?:the\s+)?screen|decrease\s+(?:screen\s+)?brightness|brightness\s+down|lower\s+brightness)\b",
    re.I,
)
_SETTINGS_NAV_RE = re.compile(
    r"^(?:(?:open|show|go\s+to|change|adjust|connect)\s+)?(?:my\s+|the\s+)?(?P<target>"
    r"windows\s+settings|settings|personalization(?:\s+background)?|display(?:\s+resolution|\s+settings)?|"
    r"bluetooth(?:\s+settings)?|wi-?fi(?:\s+settings)?|network(?:\s+settings)?|sound(?:\s+settings)?|"
    r"default\s+(?:apps|browser)|installed\s+apps|power(?:\s+mode|\s+settings)?|battery\s+settings|"
    r"language(?:\s+settings)?|accessibility(?:\s+settings)?|windows\s+update|storage(?:\s+settings)?|"
    r"printer(?:\s+settings)?)(?:\s+open)?\s*$",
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
    decision: str  # "execute" | "clarify" | "reply" | "fallback_ai"
    original_input: str
    normalized_input: str
    intent: Optional[StructuredIntent] = None
    confidence: float = 0.0
    matched_entity: str = ""
    matched_alias: str = ""
    context_used: bool = False
    parsing_latency_ms: float = 0.0
    clarification_message: str = ""
    reply_message: str = ""
    clears_pending: bool = False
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
        conversational: Optional[LocalConversationalHandler] = None,
    ) -> None:
        self.registry = registry or EntityRegistry()
        self.normalizer = normalizer or TextNormalizer()
        self.fuzzy = fuzzy or FuzzyMatcher()
        self.context_manager = context_manager or ConversationContextManager()
        self.conversational = conversational or LocalConversationalHandler()

    def parse(self, text: str, *, user_name: str = "") -> UnderstandingResult:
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

        # 0. Local conversational / frustration handling (zero AI calls)
        conv = self.conversational.match(cleaned, user_name=user_name)
        if conv is not None:
            return UnderstandingResult(
                decision="reply",
                original_input=norm.original,
                normalized_input=cleaned,
                confidence=1.0,
                matched_entity=conv.kind,
                reply_message=conv.reply,
                clears_pending=conv.clears_pending,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 0b. Execution inspection, recovery, and window-control follow-ups
        if _INSPECT_LAUNCH_RE.match(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(action="inspect_last_launch", target="last_launch"),
                confidence=1.0,
                matched_entity="inspect_last_launch",
                context_used=True,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if _RECOVER_LAUNCH_RE.match(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(action="recover_failed_launch", target="last_launch"),
                confidence=1.0,
                matched_entity="recover_failed_launch",
                context_used=True,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if _MAXIMIZE_WIN_RE.match(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(action="maximize_window", target="last_launch"),
                confidence=1.0,
                matched_entity="maximize_window",
                context_used=True,
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 0c. Bing software disambiguation ("Use Bing software itself")
        if _BING_SOFTWARE_RE.match(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(
                    action="open_website_direct",
                    target="bing",
                    target_category="website",
                    browser="chrome",
                    parameters={"url": "https://www.bing.com", "note": "Bing is a web search service rather than a standalone desktop application."},
                ),
                confidence=0.98,
                matched_entity="bing",
                matched_alias="bing software",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 0d. Environment-aware Wallpaper, Settings Navigation, and Brightness goals
        if _WALLPAPER_SETTINGS_RE.search(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(action="open_settings_page", target="personalization_background"),
                confidence=0.98,
                matched_entity="personalization_background",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if _WALLPAPER_MANUAL_RE.search(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(action="wallpaper_pick_manual", target="wallpaper"),
                confidence=0.98,
                matched_entity="wallpaper",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if _WALLPAPER_GOAL_RE.search(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(action="wallpaper_discover", target="wallpaper"),
                confidence=0.97,
                matched_entity="wallpaper",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if _BRIGHTNESS_UP_RE.search(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(
                    action="adjust_brightness",
                    target="display",
                    parameters={"delta": 15},
                ),
                confidence=0.96,
                matched_entity="brightness",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if _BRIGHTNESS_DOWN_RE.search(cleaned):
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(
                    action="adjust_brightness",
                    target="display",
                    parameters={"delta": -15},
                ),
                confidence=0.96,
                matched_entity="brightness",
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        m_set = _SETTINGS_NAV_RE.match(cleaned)
        if m_set:
            return UnderstandingResult(
                decision="execute",
                original_input=norm.original,
                normalized_input=cleaned,
                intent=StructuredIntent(
                    action="open_settings_page",
                    target=m_set.group("target").strip(),
                ),
                confidence=0.97,
                matched_entity=m_set.group("target").strip().lower(),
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

            # 3b. Dynamic Windows Application Discovery fallback (e.g. "Open Kdenlive")
            if has_open_verb and candidate_str:
                try:
                    from services.automation.app_discovery import get_app_discovery

                    discovered = get_app_discovery().resolve_or_discover(candidate_str)
                    if discovered is not None:
                        return UnderstandingResult(
                            decision="execute",
                            original_input=norm.original,
                            normalized_input=cleaned,
                            intent=StructuredIntent(
                                action="open",
                                target=discovered.display_name,
                                target_category="discovered_app",
                                browser=browser,
                                profile=profile,
                                parameters={"launch_target": discovered.launch_target},
                            ),
                            confidence=0.95,
                            matched_entity=discovered.application_id,
                            matched_alias=discovered.display_name.lower(),
                            parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                except Exception:
                    pass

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

        # 0. Negated browser modifier, e.g. "open in bing not in chrome" or "not chrome, use edge"
        m_neg = _NEGATED_BROWSER_RE.search(cleaned)
        if m_neg and ctx.last_target:
            neg_browser = m_neg.group("neg").strip().lower()
            stripped = (cleaned[: m_neg.start()] + " " + cleaned[m_neg.end() :]).strip(" ,")
            _, _, alt_browser, alt_provider = self._extract_modifiers(stripped)
            chosen_provider = alt_provider or ctx.last_search_provider
            if alt_browser and alt_browser != neg_browser:
                intent = StructuredIntent(
                    action="search" if chosen_provider else (ctx.last_action or "open"),
                    target=ctx.last_target,
                    target_category=ctx.last_target_category,
                    browser=alt_browser,
                    search_provider=chosen_provider,
                    profile=None if alt_browser != "chrome" else ctx.last_profile,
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
            # No alternative browser named -> ask concise browser clarification (never ask for Chrome profile!)
            if chosen_provider:
                self.context_manager.update(
                    action="search",
                    target=ctx.last_target,
                    target_category=ctx.last_target_category,
                    browser=ctx.last_browser,
                    search_provider=chosen_provider,
                    profile=ctx.last_profile,
                )
            prov_note = f" in {chosen_provider.capitalize()}" if chosen_provider else ""
            return UnderstandingResult(
                decision="clarify",
                original_input=original,
                normalized_input=cleaned,
                confidence=0.9,
                matched_entity=ctx.last_target,
                context_used=True,
                clarification_message=(
                    f"I'll open {ctx.last_target}{prov_note}. Which browser would you like to use "
                    f"instead of {neg_browser.capitalize()} (for example, Edge)?"
                ),
                parsing_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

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
