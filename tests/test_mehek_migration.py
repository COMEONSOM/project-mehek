from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.orchestrator import Mehek
from services.ai.llm import (
    GeminiConfigError,
    GeminiConnectionError,
    GeminiTurnResult,
    LLMClient,
    LLMConfig,
    ToolCall,
)
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus, build_default_registry
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine


def test_no_ollama_in_application_source() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for folder in ("core", "services", "configs"):
        for py_file in (repo_root / folder).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8", errors="ignore").lower()
            assert "import ollama" not in content, f"Found ollama import in {py_file}"
            assert "from ollama" not in content, f"Found ollama import in {py_file}"


def test_missing_api_key_handled_gracefully(tmp_path: Path) -> None:
    client = LLMClient(LLMConfig(api_key="", model="gemini-3.8-flash"))
    assert not client.is_configured()
    with pytest.raises(GeminiConfigError):
        client.chat([{"role": "user", "content": "Hello"}])


def test_gemini_model_default_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from configs.settings import settings

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert settings.gemini_model == "gemini-3.8-flash"
    assert LLMConfig.from_env().model == "gemini-3.8-flash"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash-custom")
    assert settings.gemini_model == "gemini-3.8-flash-custom"
    assert LLMConfig.from_env().model == "gemini-3.8-flash-custom"


def test_orchestrator_handles_missing_key_and_offline_gracefully(tmp_path: Path) -> None:
    from services.ai.groq_provider import GroqProvider

    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    personalization = PersonalizationEngine(tmp_path / "p", capture=capture)

    groq_disabled = MagicMock(spec=GroqProvider)
    groq_disabled.is_available.return_value = False

    # Missing key
    llm_missing = LLMClient(LLMConfig(api_key=""))
    mehek = Mehek(
        voice_enabled=False,
        llm=llm_missing,
        groq=groq_disabled,
        capture=capture,
        personalization=personalization,
    )
    reply = mehek.think("Explain quantum entanglement in detail", speak=False)
    assert "temporarily unavailable" in reply.lower()

    # Offline / connection error
    llm_offline = MagicMock(spec=LLMClient)
    llm_offline.is_configured.return_value = True
    llm_offline.generate_with_tools.side_effect = GeminiConnectionError(
        "Unable to reach Google Gemini API. Please check your internet connection."
    )
    mehek_offline = Mehek(
        voice_enabled=False,
        llm=llm_offline,
        groq=groq_disabled,
        capture=capture,
        personalization=personalization,
    )
    offline_reply = mehek_offline.think("Explain quantum entanglement in detail", speak=False)
    assert "temporarily unavailable" in offline_reply.lower()


def test_command_registry_validation_and_confirmation(tmp_path: Path) -> None:
    registry = build_default_registry()
    tools = registry.get_gemini_tools()
    assert len(tools) == 1
    assert len(tools[0].function_declarations) >= 10

    # Unknown command rejected
    res_unknown = registry.execute("rm_rf_everything", {})
    assert res_unknown.status == CommandStatus.FAILED

    # Missing required parameter rejected
    res_missing = registry.execute("search_google", {})
    assert res_missing.status == CommandStatus.FAILED

    # Destructive action requires confirmation
    target = tmp_path / "secret.txt"
    target.write_text("hello", encoding="utf-8")
    res_pending = registry.execute("delete_file", {"file_path": str(target)})
    assert res_pending.status == CommandStatus.PENDING_CONFIRMATION
    assert target.exists()

    # Confirmed execution succeeds
    res_ok = registry.execute("delete_file", {"file_path": str(target)}, confirmed=True)
    assert res_ok.status == CommandStatus.SUCCESS
    assert not target.exists()


def test_direct_action_skips_second_gemini_round_trip(tmp_path: Path) -> None:
    registry = CommandRegistry()
    registry.register(
        "open_chrome",
        lambda args: CommandResult(
            status=CommandStatus.SUCCESS,
            message="Opened Chrome.",
            data={"url": args.get("url", "")},
        ),
        description="Open Chrome",
        needs_followup_reasoning=False,
    )

    llm = MagicMock(spec=LLMClient)
    llm.is_configured.return_value = True
    llm.generate_with_tools.return_value = GeminiTurnResult(
        function_calls=[ToolCall(name="open_chrome", args={})],
        latency_ms=42.0,
    )

    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    personalization = PersonalizationEngine(tmp_path / "p", capture=capture)
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        registry=registry,
        capture=capture,
        personalization=personalization,
    )

    reply = mehek.think("Open the browser window for my work", speak=False)
    assert reply == "Opened Chrome."
    llm.generate_with_tools.assert_called_once()
    llm.chat.assert_not_called()


def test_followup_action_calls_gemini_once_to_summarize(tmp_path: Path) -> None:
    doc = tmp_path / "report.txt"
    doc.write_text("Quarterly revenue grew 15%.", encoding="utf-8")

    registry = build_default_registry()
    llm = MagicMock(spec=LLMClient)
    llm.is_configured.return_value = True
    llm.generate_with_tools.return_value = GeminiTurnResult(
        function_calls=[ToolCall(name="read_file_text", args={"file_path": str(doc)})],
    )
    llm.chat.return_value = "The report says quarterly revenue grew 15%."

    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    personalization = PersonalizationEngine(tmp_path / "p", capture=capture)
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        registry=registry,
        capture=capture,
        personalization=personalization,
    )

    reply = mehek.think(f"Read {doc}", speak=False)
    assert "15%" in reply
    llm.chat.assert_called_once()


def test_behavioural_capture_privacy_analytics_and_personalization(tmp_path: Path) -> None:
    capture = BehaviouralCaptureEngine(tmp_path / "behaviour.db", store_raw_transcripts=False)

    # Record 5 repeated commands + 2 workflows + 1 correction + sensitive redaction
    for i in range(5):
        capture.record_interaction(
            session_id="s1",
            user_command=f"open chrome password=mysecret{i}",
            normalized_intent="open_chrome",
            action_name="open_chrome",
            action_params={"url": "https://example.com"},
            status="success",
            first_attempt_success=True,
            is_correction=(i == 4),
            response_time_ms=120.0 + i * 10.0,
            execution_time_ms=25.0,
            app_name="chrome",
        )

    capture.record_workflow(session_id="s1", actions=["open_chrome", "launch_application"], reused=False)
    capture.record_workflow(session_id="s1", actions=["open_chrome", "launch_application"], reused=True)

    # Explicit preference cannot be overwritten by inferred preference
    capture.record_preference(key="browser", value="chrome", is_explicit=True)
    capture.record_preference(key="browser", value="edge", is_explicit=False)

    rows = capture.get_interactions()
    assert len(rows) == 5
    assert all(r["raw_command"] is None for r in rows)
    assert all("mysecret" not in r["command_signature"] for r in rows)

    prefs = capture.get_preferences(explicit_only=True)
    assert prefs[0]["value"] == "chrome"

    analytics = BehaviouralAnalytics(capture)
    summary = analytics.compute_summary()
    assert summary.total_interactions == 5
    assert summary.task_success_rate == 1.0
    assert summary.user_correction_rate == 0.2
    assert summary.workflow_reuse_rate == 0.5
    assert summary.median_response_time_ms == 140.0
    assert "open_chrome -> launch_application" in summary.repeated_workflow_frequency

    personalization = PersonalizationEngine(tmp_path / "pers", capture=capture, analytics=analytics)
    proposals = personalization.run_analysis_cycle()
    assert len(proposals) >= 2
    assert all(p.status == "pending" for p in proposals)

    # Approve workflow proposal and verify workflow_library.json updates
    wf_proposal = next(p for p in proposals if p.category == "workflow")
    approved = personalization.approve_proposal(wf_proposal.proposal_id)
    assert approved is not None and approved.status == "approved"
    assert "open_chrome -> launch_application" in personalization.get_workflows()
