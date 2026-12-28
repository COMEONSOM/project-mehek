# tests/test_oblique_evolution.py
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from core.orchestrator import Mehek
from services.ai.groq_provider import GroqProvider
from services.ai.llm import GeminiTurnResult, LLMClient, ToolCall
from services.ai.provider import AIProviderManager, GeminiProvider
from services.automation.app_discovery import (
    AppDiscoveryEngine,
    ApplicationCatalog,
    ApplicationRecord,
)
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.automation.execution_verifier import LaunchRecord, get_execution_ledger
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.oblique.experience_memory import ObliqueExperienceMemory


def _make_orchestrator(tmp_path: Path):
    capture = BehaviouralCaptureEngine(db_path=tmp_path / "behaviour.db")
    analytics = BehaviouralAnalytics(capture)
    personalization = PersonalizationEngine(capture=capture, analytics=analytics)
    exp_mem = ObliqueExperienceMemory(db_path=tmp_path / "behaviour.db")

    mock_llm = MagicMock(spec=LLMClient)
    mock_groq = MagicMock(spec=GroqProvider)
    mock_groq.is_available.return_value = False
    pm = AIProviderManager(groq=mock_groq, primary=GeminiProvider(mock_llm))

    registry = CommandRegistry()
    registry.register("launch_application", lambda args: CommandResult(CommandStatus.SUCCESS, f"Launched {args.get('app_name')}.", data=args))
    registry.register("open_website", lambda args: CommandResult(CommandStatus.SUCCESS, f"Opened {args.get('url')}.", data=args))
    registry.register("maximize_window", lambda args: CommandResult(CommandStatus.SUCCESS, "Maximized window.", data=args))
    registry.register("get_datetime", lambda args: CommandResult(CommandStatus.SUCCESS, "Current date and time: Test.", data={"iso": "2026-01-01"}))

    m = Mehek(
        voice_enabled=False,
        llm=mock_llm,
        groq=mock_groq,
        provider_manager=pm,
        registry=registry,
        capture=capture,
        analytics=analytics,
        personalization=personalization,
        experience_memory=exp_mem,
    )
    return m, mock_groq, mock_llm, exp_mem


def test_application_catalog_fuzzy_resolution_and_persistence(tmp_path: Path):
    catalog_path = tmp_path / "application_catalog.json"
    cat = ApplicationCatalog(catalog_path=catalog_path)
    cat.upsert(
        ApplicationRecord(
            application_id="kdenlive",
            display_name="Kdenlive",
            aliases=["kdenlive", "kden live", "video editor"],
            launch_target=r"C:\Program Files\kdenlive\bin\kdenlive.exe",
            discovery_source="start_menu",
        )
    )
    cat.save()

    reloaded = ApplicationCatalog(catalog_path=catalog_path)
    assert reloaded.resolve("kdenlive") is not None
    assert reloaded.resolve("kden live") is not None
    assert reloaded.resolve("video editor") is not None
    assert reloaded.resolve("kdenliv").application_id == "kdenlive"


def test_bing_software_disambiguation_uses_zero_cloud_calls(tmp_path: Path):
    m, mock_groq, mock_llm, _ = _make_orchestrator(tmp_path)
    reply = m.think("Use Bing software itself", speak=False)
    assert "bing.com" in reply.lower()
    mock_groq.generate_with_tools.assert_not_called()
    mock_llm.generate_with_tools.assert_not_called()


def test_launch_inspection_recovery_and_maximize_followups(tmp_path: Path):
    m, mock_groq, mock_llm, _ = _make_orchestrator(tmp_path)
    ledger = get_execution_ledger()
    ledger.record_launch(
        LaunchRecord(
            action_name="launch_application",
            app_name="PowerShell",
            target=r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            pid=None,
            window_title="Windows PowerShell",
            window_visible=False,
            process_running=False,
            verified=False,
        )
    )

    inspect_reply = m.think("Where did you launch it?", speak=False)
    assert "powershell" in inspect_reply.lower()

    recover_reply = m.think("It did not open", speak=False)
    assert "powershell" in recover_reply.lower()

    max_reply = m.think("Maximize it", speak=False)
    assert "maximized" in max_reply.lower()

    mock_groq.generate_with_tools.assert_not_called()
    mock_llm.generate_with_tools.assert_not_called()


def test_experience_distillation_and_local_reuse(tmp_path: Path):
    m, mock_groq, mock_llm, exp_mem = _make_orchestrator(tmp_path)

    # First time: unfamiliar wording goes to Gemini (since mock_groq.is_configured is False)
    mock_llm.generate_with_tools.return_value = GeminiTurnResult(
        text="",
        function_calls=[ToolCall(name="get_datetime", args={})],
    )
    first_reply = m.think("Tell me the exact calendar clock readout right now", speak=False)
    assert "2026" in first_reply or "current date and time" in first_reply.lower()
    assert mock_llm.generate_with_tools.call_count == 1

    # Verify it was distilled into Oblique AI experience memory
    match = exp_mem.retrieve_similar_experience("Tell me the exact calendar clock readout right now")
    assert match is not None
    assert match.tool_name == "get_datetime"

    # Second time: similar phrasing executes locally via Oblique Experience Memory with 0 cloud calls!
    mock_llm.generate_with_tools.reset_mock()
    second_reply = m.think("Tell me the exact calendar clock readout", speak=False)
    assert "current date and time" in second_reply.lower()
    mock_llm.generate_with_tools.assert_not_called()
    mock_groq.generate_with_tools.assert_not_called()


def test_destructive_tools_not_distilled_and_secrets_redacted(tmp_path: Path):
    exp_mem = ObliqueExperienceMemory(db_path=tmp_path / "mem.db")
    assert exp_mem.distill_cloud_experience(
        raw_command="delete my file",
        tool_name="delete_file",
        tool_args={"path": "C:/secret.txt"},
        source_provider="gemini",
        result_summary="deleted",
        verified=True,
    ) is None

    exp_mem.distill_cloud_experience(
        raw_command="open website with key gsk_1234567890abcdef",
        tool_name="open_website",
        tool_args={"url": "https://example.com"},
        source_provider="groq",
        result_summary="ok AIzaSyDummySecret123",
        verified=True,
    )
    out = exp_mem.export_training_dataset(output_path=tmp_path / "dataset.json")
    content = out.read_text(encoding="utf-8")
    assert "gsk_1234567890abcdef" not in content
    assert "AIzaSyDummySecret123" not in content
    assert "[REDACTED]" in content
