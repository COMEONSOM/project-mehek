# tests/test_three_operating_modes.py
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_model_manager import GroqModelManager
from services.ai.groq_provider import GroqProvider, GroqUnavailableError
from services.ai.llm import GeminiError, GeminiTurnResult, LLMClient
from services.ai.operating_mode import OperatingModeManager
from services.ai.prompt_guard import PromptGuardService
from services.ai.provider import AIProviderManager, GeminiProvider, LocalAIProvider
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.oblique.experience_memory import ObliqueExperienceMemory


def _build_stack(tmp_path: Path, mode: str):
    mode_mgr = OperatingModeManager(storage_path=tmp_path / "op_mode.json")
    mode_mgr.set_mode(mode)
    budget = UsageBudgetTracker(storage_path=tmp_path / "budget.json")
    model_mgr = GroqModelManager(
        api_key="gsk_test",
        db_path=tmp_path / "b.db",
        cache_path=tmp_path / "cache.json",
    )

    mock_groq = MagicMock(spec=GroqProvider)
    mock_groq.model = "openai/gpt-oss-20b"
    mock_groq.is_available.return_value = True

    mock_llm = MagicMock(spec=LLMClient)
    mock_llm.is_configured.return_value = True

    mock_ollama = MagicMock(spec=LocalAIProvider)
    mock_ollama.name = "ollama"
    mock_ollama.model = "qwen3:8b"
    mock_ollama.is_available.return_value = True

    pm = AIProviderManager(
        groq=mock_groq,
        primary=GeminiProvider(mock_llm),
        fallback=mock_ollama,
        budget=budget,
        model_manager=model_mgr,
        mode_manager=mode_mgr,
        local_fallback_enabled=True,
    )

    capture = BehaviouralCaptureEngine(db_path=tmp_path / "b.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(capture=capture, analytics=analytics)
    exp = ObliqueExperienceMemory(db_path=tmp_path / "b.db")

    reg = CommandRegistry()
    reg.register("open_website", lambda args: CommandResult(CommandStatus.SUCCESS, f"Opened {args.get('url')}"))

    mehek = Mehek(
        voice_enabled=False,
        llm=mock_llm,
        groq=mock_groq,
        provider_manager=pm,
        budget=budget,
        registry=reg,
        capture=capture,
        analytics=analytics,
        personalization=pers,
        experience_memory=exp,
    )
    return mehek, mode_mgr, model_mgr, mock_groq, mock_llm, mock_ollama


def test_operating_mode_persistence_across_restart(tmp_path: Path):
    p = tmp_path / "op_mode.json"
    m1 = OperatingModeManager(storage_path=p)
    assert m1.set_mode("private") == "private"
    assert m1.get_allowed_providers() == ["oblique_ai", "ollama"]
    assert m1.get_blocked_providers() == ["groq", "gemini"]

    m2 = OperatingModeManager(storage_path=p)
    assert m2.get_mode() == "private"
    assert m2.validate_provider_request("groq")[0] is False
    assert m2.validate_provider_request("gemini")[0] is False
    assert m2.validate_provider_request("ollama")[0] is True


def test_internet_mode_blocks_ollama_even_if_cloud_fails(tmp_path: Path):
    mehek, _, _, mock_groq, mock_llm, mock_ollama = _build_stack(tmp_path, "internet")
    mock_groq.generate_with_tools.side_effect = GroqUnavailableError("503", status_code=503)
    mock_llm.generate_with_tools.side_effect = GeminiError("503")

    reply = mehek.think("Explain quantum entanglement in 2 sentences", speak=False)
    assert "temporarily unavailable" in reply.lower()
    mock_ollama.generate_with_tools.assert_not_called()


def test_private_mode_blocks_all_cloud_ai_and_uses_ollama_and_oblique(tmp_path: Path):
    mehek, mode_mgr, model_mgr, mock_groq, mock_llm, mock_ollama = _build_stack(tmp_path, "private")
    mock_ollama.generate_with_tools.return_value = GeminiTurnResult(text="Local Qwen response", model="qwen3:8b")

    # 1. Deterministic Oblique command still works in Private Mode
    wa_reply = mehek.think("Open YouTube", speak=False)
    assert "youtube" in wa_reply.lower()

    # 2. Reasoning goes to Local Ollama / Qwen, NEVER Groq or Gemini
    qwen_reply = mehek.think("Summarize local privacy principles in 2 sentences", speak=False)
    assert qwen_reply == "Local Qwen response"
    mock_groq.generate_with_tools.assert_not_called()
    mock_llm.generate_with_tools.assert_not_called()
    mock_ollama.generate_with_tools.assert_called_once()

    # 3. Remote Groq discovery is blocked in Private Mode
    with MagicMock() as _:
        # Temporarily bind global singleton or check validate_provider_request directly
        assert mode_mgr.validate_provider_request("groq")[0] is False
        assert mode_mgr.validate_provider_request("gemini")[0] is False


def test_adaptive_mode_priority_and_live_mode_switching(tmp_path: Path):
    mehek, mode_mgr, _, mock_groq, mock_llm, mock_ollama = _build_stack(tmp_path, "adaptive")
    mock_groq.generate_with_tools.side_effect = GroqUnavailableError("503", status_code=503)
    mock_llm.generate_with_tools.side_effect = GeminiError("offline")
    mock_ollama.generate_with_tools.return_value = GeminiTurnResult(text="Adaptive fallback Qwen", model="qwen3:8b")

    # In Adaptive Mode: Oblique -> Groq -> Gemini -> Ollama
    r1 = mehek.think("Design a backup checklist for my project", speak=False)
    assert r1 == "Adaptive fallback Qwen"
    assert mock_groq.generate_with_tools.call_count >= 1
    assert mock_llm.generate_with_tools.call_count == 1
    assert mock_ollama.generate_with_tools.call_count == 1

    # Switch Adaptive -> Private -> Internet without losing history
    mock_groq.generate_with_tools.reset_mock()
    mock_llm.generate_with_tools.reset_mock()
    mock_ollama.generate_with_tools.reset_mock()

    mode_mgr.set_mode("private")
    r2 = mehek.think("Another local reasoning question for Qwen", speak=False)
    assert r2 == "Adaptive fallback Qwen"
    mock_groq.generate_with_tools.assert_not_called()
    mock_llm.generate_with_tools.assert_not_called()

    mode_mgr.set_mode("internet")
    mock_groq.generate_with_tools.side_effect = None
    mock_groq.generate_with_tools.return_value = GeminiTurnResult(text="Groq cloud reply")
    r3 = mehek.think("Now answer using cloud intelligence", speak=False)
    assert r3 == "Groq cloud reply"
    mock_ollama.generate_with_tools.assert_called_once()  # unchanged from r2!
