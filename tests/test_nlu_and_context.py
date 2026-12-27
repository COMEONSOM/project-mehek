from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.llm import LLMClient
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.nlu.context import ConversationContextManager
from services.nlu.engine import CommandUnderstandingEngine
from services.nlu.fuzzy import FuzzyMatcher
from services.nlu.registry import EntityDefinition, EntityRegistry


def _make_nlu(tmp_path: Path, *, ttl_seconds: float = 180.0) -> CommandUnderstandingEngine:
    reg = EntityRegistry(tmp_path / "entity_registry.json")
    ctx = ConversationContextManager(ttl_seconds=ttl_seconds)
    return CommandUnderstandingEngine(registry=reg, context_manager=ctx)


def test_fuzzy_spelling_recognition_without_hardcoded_typos(tmp_path: Path) -> None:
    # Use canonical-only aliases to prove fuzzy matching itself resolves typos
    fuzzy = FuzzyMatcher()
    canonical_only = {
        "whatsapp": ["whatsapp"],
        "youtube": ["youtube"],
        "instagram": ["instagram"],
        "facebook": ["facebook"],
    }
    for typo, expected in (
        ("whatspp", "whatsapp"),
        ("whatsap", "whatsapp"),
        ("watsapp", "whatsapp"),
        ("whatapp", "whatsapp"),
        ("youtub", "youtube"),
        ("instgram", "instagram"),
        ("facebok", "facebook"),
    ):
        res = fuzzy.match(typo, canonical_only)
        assert res.best is not None and res.best.entity == expected, f"Failed for {typo}: {res}"
        assert res.confidence_level == "high", f"Expected high confidence for {typo}: {res.best}"


def test_normalization_and_bengali_english_mixed_commands(tmp_path: Path) -> None:
    nlu = _make_nlu(tmp_path)
    for phrase in (
        "OPEN WHATSAPP",
        "Open Whats App",
        "open   whatspp",
        "whatsapp kholo",
    ):
        res = nlu.parse(phrase)
        assert res.decision == "execute", f"Failed on {phrase}: {res}"
        assert res.intent is not None
        assert res.intent.target == "whatsapp"


def test_intent_composition_browser_vs_search_provider_and_profile(tmp_path: Path) -> None:
    nlu = _make_nlu(tmp_path)

    r1 = nlu.parse("Open WhatsApp in Bing")
    assert r1.decision == "execute" and r1.intent is not None
    assert r1.intent.target == "whatsapp"
    assert r1.intent.search_provider == "bing"
    assert r1.intent.browser == "chrome"

    r2 = nlu.parse("Open YouTube in Chrome")
    assert r2.decision == "execute" and r2.intent is not None
    assert r2.intent.target == "youtube"
    assert r2.intent.browser == "chrome"
    assert r2.intent.search_provider is None

    r3 = nlu.parse("Open Instagram using Personal profile")
    assert r3.decision == "execute" and r3.intent is not None
    assert r3.intent.target == "instagram"
    assert (r3.intent.profile or "").lower() == "personal"

    r4 = nlu.parse("Search Linear Programming in Bing")
    assert r4.decision == "execute" and r4.intent is not None
    assert r4.intent.action == "search"
    assert r4.intent.target.lower() == "linear programming"
    assert r4.intent.search_provider == "bing"

    r5 = nlu.parse("Search MBA Finance using Work profile")
    assert r5.decision == "execute" and r5.intent is not None
    assert r5.intent.action == "search"
    assert r5.intent.target.lower() == "mba finance"
    assert (r5.intent.profile or "").lower() == "work"


def test_contextual_command_composition_all_five_scenarios_zero_ai(tmp_path: Path) -> None:
    executed: list[tuple[str, dict]] = []
    registry = CommandRegistry()
    registry.register(
        "open_website",
        lambda args: executed.append(("open_website", args)) or CommandResult(CommandStatus.SUCCESS, "Opened website.", args),
    )
    registry.register(
        "search_web",
        lambda args: executed.append(("search_web", args)) or CommandResult(CommandStatus.SUCCESS, "Searched web.", args),
    )
    registry.register(
        "search_google",
        lambda args: executed.append(("search_google", args)) or CommandResult(CommandStatus.SUCCESS, "Searched Google.", args),
    )
    registry.register(
        "search_pdfs",
        lambda args: executed.append(("search_pdfs", args)) or CommandResult(CommandStatus.SUCCESS, "Found PDF.", args),
    )

    llm = MagicMock(spec=LLMClient)
    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(tmp_path / "pers", capture=capture, analytics=analytics)
    nlu = _make_nlu(tmp_path)

    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        budget=UsageBudgetTracker(tmp_path / "budget.json"),
        registry=registry,
        nlu=nlu,
        capture=capture,
        analytics=analytics,
        personalization=pers,
    )

    # 1. Open WhatsApp -> Open in Bing
    mehek.think("Open WhatsApp", speak=False)
    mehek.think("Open in Bing", speak=False)
    assert executed[-1] == ("search_web", {"query": "whatsapp", "search_provider": "bing", "browser": "chrome"})

    # 2. Open YouTube -> Use Work profile
    mehek.think("Open YouTube", speak=False)
    mehek.think("Use Work profile", speak=False)
    assert executed[-1][0] == "open_website"
    assert executed[-1][1]["profile_name"].lower() == "work"

    # 3. Search Google for Linear Programming -> Actually use Bing
    mehek.think("Search Google for Linear Programming", speak=False)
    mehek.think("Actually use Bing", speak=False)
    assert executed[-1][0] == "search_web"
    assert executed[-1][1]["query"].lower() == "linear programming"
    assert executed[-1][1]["search_provider"] == "bing"

    # 4. Open Instagram -> Use Edge instead
    mehek.think("Open Instagram", speak=False)
    mehek.think("Use Edge instead", speak=False)
    assert executed[-1][0] == "open_website"
    assert executed[-1][1]["browser"] == "edge"

    # 5. Find my latest PDF -> Search only Downloads
    mehek.think("Find my latest PDF", speak=False)
    mehek.think("Search only Downloads", speak=False)
    assert executed[-1][0] == "search_pdfs"
    assert executed[-1][1]["folder"] == "downloads"

    # Zero Gemini API calls across all 10 commands!
    llm.generate_with_tools.assert_not_called()
    llm.chat.assert_not_called()

    rows = capture.get_interactions()
    assert len(rows) == 10
    assert any(r["context_used"] == 1 for r in rows)


def test_ambiguity_sensitive_guard_and_expired_context(tmp_path: Path) -> None:
    # 1. Competing similarity scores -> clarify (never guesses)
    fuzzy = FuzzyMatcher(high_threshold=0.88, medium_threshold=0.72, min_margin=0.06)
    competing = {
        "app_alpha": ["myportal_a"],
        "app_beta": ["myportal_b"],
    }
    res_comp = fuzzy.match("myportal_x", competing)
    assert res_comp.confidence_level == "medium"

    # 2. Sensitive command never auto-executed via fuzzy matching
    nlu = _make_nlu(tmp_path, ttl_seconds=0.01)
    res_sens = nlu.parse("delete my whatspp backup")
    assert res_sens.decision == "fallback_ai"

    # 3. Expired context does not apply to follow-up
    nlu.context_manager.update(action="open", target="whatsapp", target_category="website")
    time.sleep(0.02)
    res_exp = nlu.parse("Open in Bing")
    assert res_exp.context_used is False
    assert res_exp.decision == "fallback_ai"

    # 4. Medium confidence clarification in Mehek
    reg = EntityRegistry(tmp_path / "er2.json")
    reg.register_entity(EntityDefinition("portal_one", "website", ["portal_one"]))
    reg.register_entity(EntityDefinition("portal_two", "website", ["portal_two"]))
    nlu2 = CommandUnderstandingEngine(registry=reg, fuzzy=FuzzyMatcher(min_margin=0.08))
    res_clarify = nlu2.parse("open portal_onw")
    # Either high confidence to portal_one or clarify — never wrong entity
    assert res_clarify.matched_entity == "portal_one"
