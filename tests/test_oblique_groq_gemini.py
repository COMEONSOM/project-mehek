from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_provider import GroqError, GroqProvider, GroqUnavailableError
from services.ai.llm import GeminiError, GeminiTurnResult, LLMClient, ToolCall
from services.ai.provider import AIProviderManager, GeminiProvider
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.nlu.context import ConversationContextManager
from services.nlu.engine import CommandUnderstandingEngine
from services.nlu.registry import EntityRegistry


def _make_stack(tmp_path: Path, *, groq: GroqProvider, llm: LLMClient):
    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(tmp_path / "pers", capture=capture, analytics=analytics)
    budget = UsageBudgetTracker(tmp_path / "budget.json")
    nlu = CommandUnderstandingEngine(
        registry=EntityRegistry(tmp_path / "er.json"),
        context_manager=ConversationContextManager(),
    )
    registry = CommandRegistry()
    registry.register(
        "open_website",
        lambda args: CommandResult(CommandStatus.SUCCESS, f"Opened {args['url']}.", args),
    )
    registry.register(
        "run_diagnostic",
        lambda args: CommandResult(CommandStatus.SUCCESS, "Python 3.14.0", args),
    )

    events: list[tuple[str, str, str]] = []
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        groq=groq,
        provider_manager=AIProviderManager(groq=groq, primary=GeminiProvider(llm), budget=budget),
        budget=budget,
        registry=registry,
        nlu=nlu,
        capture=capture,
        analytics=analytics,
        personalization=pers,
        on_provider_status=lambda p, s, m: events.append((p, s, m)),
    )
    return mehek, capture, events


def test_oblique_ai_executes_with_zero_groq_and_zero_gemini(tmp_path: Path) -> None:
    groq = MagicMock(spec=GroqProvider)
    llm = MagicMock(spec=LLMClient)
    mehek, capture, events = _make_stack(tmp_path, groq=groq, llm=llm)

    reply = mehek.think("open whatspp", speak=False)
    assert "https://web.whatsapp.com" in reply
    groq.generate_with_tools.assert_not_called()
    llm.generate_with_tools.assert_not_called()

    assert events[0] == ("oblique_ai", "running", "Oblique AI is running")
    assert events[-1] == ("oblique_ai", "completed", "Oblique AI completed the request.")
    assert capture.get_interactions()[0]["execution_source"] == "oblique_ai"


def test_groq_handles_unfamiliar_request_without_calling_gemini(tmp_path: Path) -> None:
    groq = MagicMock(spec=GroqProvider)
    groq.model = "llama-3.3-70b-versatile"
    groq.is_available.return_value = True
    groq.generate_with_tools.return_value = GeminiTurnResult(
        function_calls=[ToolCall(name="run_diagnostic", args={"preset_name": "python_version"})],
        model_content={"usage": {"prompt_tokens": 12, "output_tokens": 8, "total_tokens": 20}},
    )
    llm = MagicMock(spec=LLMClient)
    mehek, capture, events = _make_stack(tmp_path, groq=groq, llm=llm)

    reply = mehek.think("Please inspect the interpreter runtime version for my debugging session", speak=False)
    assert "Python 3.14.0" in reply
    groq.generate_with_tools.assert_called_once()
    llm.generate_with_tools.assert_not_called()

    assert any(p == "groq" and s == "running" and msg.startswith("Groq is running") for p, s, msg in events)
    assert ("groq", "completed", "Groq completed the request.") in events
    assert capture.get_interactions()[0]["execution_source"] == "groq"


def test_groq_503_504_quota_triggers_gemini_fallback_with_clean_messages(tmp_path: Path) -> None:
    for err in (
        GroqUnavailableError("Groq 503", status_code=503, category="http_error"),
        GroqUnavailableError("Groq 504", status_code=504, category="timeout"),
        GroqUnavailableError("Groq 429", status_code=429, category="rate_limit"),
    ):
        groq = MagicMock(spec=GroqProvider)
        groq.model = "llama-3.3-70b-versatile"
        groq.is_available.return_value = True
        groq.generate_with_tools.side_effect = err

        llm = MagicMock(spec=LLMClient)
        llm.is_configured.return_value = True
        llm.generate_with_tools.return_value = GeminiTurnResult(
            text="Here is a clear explanation.",
            latency_ms=40.0,
        )

        mehek, capture, events = _make_stack(tmp_path / str(err.status_code), groq=groq, llm=llm)
        reply = mehek.think("Explain simplex duality in linear programming", speak=False)

        assert reply == "Here is a clear explanation."
        assert ("groq", "unavailable", "Groq is unavailable. Switching to Gemini...") in events
        assert ("gemini", "running", "Gemini is running") in events
        assert ("gemini", "completed", "Gemini completed the request.") in events
        assert capture.get_interactions()[0]["execution_source"] == "gemini"


def test_both_cloud_providers_fail_shows_clean_message_no_raw_json(tmp_path: Path) -> None:
    groq = MagicMock(spec=GroqProvider)
    groq.model = "llama-3.3-70b-versatile"
    groq.is_available.return_value = True
    groq.generate_with_tools.side_effect = GroqUnavailableError(
        "Groq API error: 503 UNAVAILABLE {'error': {'code': 503}}",
        status_code=503,
    )

    llm = MagicMock(spec=LLMClient)
    llm.is_configured.return_value = True
    llm.generate_with_tools.side_effect = GeminiError(
        "Gemini API error: 504 DEADLINE_EXCEEDED {'error': {'status': 'DEADLINE_EXCEEDED'}}"
    )

    mehek, _, _ = _make_stack(tmp_path, groq=groq, llm=llm)
    reply = mehek.think("Explain quantum computing error correction", speak=False)

    assert "DEADLINE_EXCEEDED" not in reply
    assert "{'error'" not in reply
    assert "Cloud AI services are temporarily unavailable" in reply


def test_invalid_groq_tool_call_rejected_safely(tmp_path: Path) -> None:
    groq = MagicMock(spec=GroqProvider)
    groq.model = "llama-3.3-70b-versatile"
    groq.is_available.return_value = True
    groq.generate_with_tools.return_value = GeminiTurnResult(
        function_calls=[ToolCall(name="rm_rf_system", args={})],
    )
    llm = MagicMock(spec=LLMClient)
    mehek, _, _ = _make_stack(tmp_path, groq=groq, llm=llm)

    reply = mehek.think("Do something unallowlisted", speak=False)
    assert "not registered" in reply.lower()
    llm.generate_with_tools.assert_not_called()


def test_branding_asset_exists() -> None:
    orig = Path("desktop/assets/branding/only-mehek-original.png")
    ico = Path("desktop/assets/branding/mehek-icon.ico")
    assert orig.exists() and orig.stat().st_size > 0
    assert ico.exists() and ico.stat().st_size > 0
