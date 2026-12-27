from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.llm import GeminiError, GeminiTurnResult, LLMClient, ToolCall
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus, build_default_registry
from services.automation.fast_commands import FastCommandMatcher
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine


def _build_mehek(tmp_path: Path, *, llm: LLMClient, registry: CommandRegistry) -> tuple[Mehek, BehaviouralCaptureEngine]:
    capture = BehaviouralCaptureEngine(tmp_path / "behaviour.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(tmp_path / "pers", capture=capture, analytics=analytics)
    budget = UsageBudgetTracker(tmp_path / "budget.json")
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        budget=budget,
        registry=registry,
        capture=capture,
        analytics=analytics,
        personalization=pers,
    )
    return mehek, capture


def test_python_version_commands_use_deterministic_engine(tmp_path: Path) -> None:
    phrases = [
        "Check my Python version",
        "What Python version am I using?",
        "Show Python version",
        "Python version",
        "Check installed Python",
    ]
    llm = MagicMock(spec=LLMClient)
    registry = build_default_registry()
    mehek, capture = _build_mehek(tmp_path, llm=llm, registry=registry)

    for phrase in phrases:
        reply = mehek.think(phrase, speak=False)
        assert "Python" in reply

    llm.generate_with_tools.assert_not_called()
    llm.chat.assert_not_called()
    rows = capture.get_interactions()
    assert len(rows) == len(phrases)
    assert all(r["execution_source"] == "deterministic_fast_path" for r in rows)


def test_pdf_search_aliases_and_open_powershell_and_google_search_without_gemini(tmp_path: Path) -> None:
    matcher = FastCommandMatcher()
    for alias in (
        "Find my latest PDF",
        "Find latest PDF",
        "Find recent PDFs",
        "Find PDF in Downloads",
        "Search my documents",
    ):
        assert matcher.match(alias) is not None, f"Expected fast match for {alias}"

    ps_match = matcher.match("Open PowerShell")
    assert ps_match is not None
    assert ps_match.action_name == "launch_application"
    assert ps_match.arguments == {"app_name": "powershell"}

    g_match = matcher.match("Search Google for Linear Programming")
    assert g_match is not None
    assert g_match.action_name == "search_google"
    assert g_match.arguments == {"query": "Linear Programming"}

    executed: list[str] = []
    registry = CommandRegistry()
    registry.register(
        "launch_application",
        lambda args: executed.append(f"app:{args['app_name']}") or CommandResult(CommandStatus.SUCCESS, "Launched powershell.", {}),
    )
    registry.register(
        "search_google",
        lambda args: executed.append(f"google:{args['query']}") or CommandResult(CommandStatus.SUCCESS, "Searched Google.", {}),
    )

    llm = MagicMock(spec=LLMClient)
    mehek, capture = _build_mehek(tmp_path, llm=llm, registry=registry)
    mehek.think("Open PowerShell", speak=False)
    mehek.think("Search Google for Linear Programming", speak=False)

    assert executed == ["app:powershell", "google:Linear Programming"]
    llm.generate_with_tools.assert_not_called()
    assert all(r["execution_source"] == "deterministic_fast_path" for r in capture.get_interactions())


def test_unknown_natural_language_uses_gemini(tmp_path: Path) -> None:
    llm = MagicMock(spec=LLMClient)
    llm.generate_with_tools.return_value = GeminiTurnResult(
        text="Your build may fail if a dependency is missing.",
        latency_ms=50.0,
    )
    registry = build_default_registry()
    mehek, capture = _build_mehek(tmp_path, llm=llm, registry=registry)

    reply = mehek.think("Explain why my React build might fail on Windows", speak=False)
    assert "dependency" in reply
    llm.generate_with_tools.assert_called_once()
    assert capture.get_interactions()[0]["execution_source"] == "gemini_chat"


def test_function_call_response_parsed_without_touching_response_text() -> None:
    class StrictResponse:
        function_calls = [SimpleNamespace(name="search_pdfs", args={"folder": "downloads"}, id="c1")]
        candidates = [
            SimpleNamespace(
                content=SimpleNamespace(parts=[SimpleNamespace(function_call=SimpleNamespace(name="search_pdfs", args={"folder": "downloads"}, id="c1"), text=None)]),
                finish_reason="STOP",
            )
        ]

        @property
        def text(self):
            raise AssertionError("response.text should not be accessed when function_calls are present")

    resp = StrictResponse()
    calls = LLMClient._extract_function_calls(resp)
    assert len(calls) == 1
    assert calls[0].name == "search_pdfs"
    assert calls[0].args == {"folder": "downloads"}
    assert LLMClient._extract_model_content(resp) is resp.candidates[0].content


def test_failed_followup_does_not_reexecute_action(tmp_path: Path) -> None:
    exec_count = 0

    def run_doc_search(args: dict) -> CommandResult:
        nonlocal exec_count
        exec_count += 1
        return CommandResult(
            status=CommandStatus.SUCCESS,
            message="Found 1 document: notes.txt",
            data={"matches": ["C:/Users/test/notes.txt"]},
            needs_followup_reasoning=True,
        )

    registry = CommandRegistry()
    registry.register("find_local_document", run_doc_search, needs_followup_reasoning=True)

    llm = MagicMock(spec=LLMClient)
    llm.generate_with_tools.return_value = GeminiTurnResult(
        function_calls=[ToolCall(name="find_local_document", args={"query": "notes"})],
        model_content=SimpleNamespace(role="model", parts=[]),
    )
    llm.continue_with_tool_results.side_effect = GeminiError("503 Service Unavailable")

    mehek, capture = _build_mehek(tmp_path, llm=llm, registry=registry)
    reply = mehek.think("Find my notes from last week and summarize them", speak=False)

    assert exec_count == 1
    assert "notes.txt" in reply
    llm.generate_with_tools.assert_called_once()
    llm.continue_with_tool_results.assert_called_once()
    assert capture.get_interactions()[0]["execution_source"] == "gemini_tool"
