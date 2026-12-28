# tests/test_oblique_continuous_learning.py
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_model_manager import GroqModelManager
from services.ai.groq_provider import GroqProvider
from services.ai.llm import GeminiTurnResult, LLMClient, ToolCall
from services.ai.operating_mode import OperatingModeManager
from services.ai.provider import AIProviderManager, GeminiProvider, LocalAIProvider
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.memory.chroma_store import ChromaStore
from services.memory.memory_manager import MemoryManager
from services.memory.profile_memory import ProfileMemory
from services.oblique.experience_memory import ObliqueExperienceMemory


def _make_cold_start_mehek(
    tmp_path: Path,
    *,
    voice_enabled: bool = False,
    groq_side_effect=None,
):
    profile_mem = ProfileMemory(storage_path=tmp_path / "profile.json")
    chroma = ChromaStore(path=tmp_path / "chroma")
    mem_mgr = MemoryManager(store=chroma, profile_memory=profile_mem)

    capture = BehaviouralCaptureEngine(db_path=tmp_path / "behaviour.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(capture=capture, analytics=analytics)
    exp = ObliqueExperienceMemory(db_path=tmp_path / "behaviour.db")

    mode_mgr = OperatingModeManager(storage_path=tmp_path / "op_mode.json")
    mode_mgr.set_mode("adaptive")
    budget = UsageBudgetTracker(storage_path=tmp_path / "budget.json")
    model_mgr = GroqModelManager(
        api_key="gsk_test",
        db_path=tmp_path / "behaviour.db",
        cache_path=tmp_path / "cache.json",
    )

    mock_groq = MagicMock(spec=GroqProvider)
    mock_groq.model = "openai/gpt-oss-20b"
    mock_groq.is_available.return_value = True
    if groq_side_effect is not None:
        mock_groq.generate_with_tools.return_value = groq_side_effect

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

    reg = CommandRegistry()
    reg.register("get_datetime", lambda _args: CommandResult(CommandStatus.SUCCESS, "Current date and time: Test."))

    events = []
    m = Mehek(
        voice_enabled=voice_enabled,
        llm=mock_llm,
        groq=mock_groq,
        provider_manager=pm,
        budget=budget,
        registry=reg,
        memory=mem_mgr,
        capture=capture,
        analytics=analytics,
        personalization=pers,
        experience_memory=exp,
        on_provider_status=lambda p, s, msg: events.append((p, s, msg)),
    )
    return m, mock_groq, mock_llm, mock_ollama, events


def test_profile_learning_correction_and_cold_start_restart_text_and_voice(tmp_path: Path):
    # Session 1: Initial statement + Correction
    m1, groq1, llm1, ollama1, events1 = _make_cold_start_mehek(tmp_path, voice_enabled=False)

    r1 = m1.think("My name is Somrat Banerjee. You can call me Somu.", speak=False)
    assert "somrat banerjee" in r1.lower()
    assert "somu" in r1.lower()
    groq1.generate_with_tools.assert_not_called()
    llm1.generate_with_tools.assert_not_called()

    r2 = m1.think(
        "My name is Somnath Banerjee, not Somrat. The correct spelling is Somnath. You can call me Somu.",
        speak=False,
    )
    assert "somnath banerjee" in r2.lower()
    assert "somu" in r2.lower()
    assert any(msg == "USER_CORRECTION_APPLIED" for _, _, msg in events1)
    groq1.generate_with_tools.assert_not_called()
    llm1.generate_with_tools.assert_not_called()

    # Verify superseded audit trail recorded Somrat Banerjee -> Somnath Banerjee
    sup = m1.memory_controller.inspect_memories()["superseded"]
    assert any(item["previous_value"] == "Somrat Banerjee" and item["new_value"] == "Somnath Banerjee" for item in sup)

    # Session 2: Complete cold-start restart (new Mehek instance, zero conversation history)
    for voice_flag in (False, True):
        m2, groq2, llm2, ollama2, events2 = _make_cold_start_mehek(tmp_path, voice_enabled=voice_flag)
        # Disable cloud providers completely to guarantee zero external reliance
        groq2.is_available.return_value = False
        llm2.is_configured.return_value = False

        queries = [
            ("What is my name?", "somnath banerjee"),
            ("Do you know who I am?", "somnath banerjee"),
            ("What is my full name?", "somnath banerjee"),
            ("What should you call me?", "somu"),
            ("আমার নাম কী?", "somnath banerjee"),
            ("আমাকে কী নামে ডাকবে?", "somu"),
        ]
        for q, expected in queries:
            ans = m2.think(q, speak=False)
            assert expected in ans.lower(), f"Query {q!r} returned {ans!r}"
            assert "somrat" not in ans.lower()

        groq2.generate_with_tools.assert_not_called()
        llm2.generate_with_tools.assert_not_called()
        ollama2.generate_with_tools.assert_not_called()
        assert any(msg == "MEMORY_RETRIEVED" for _, _, msg in events2)


def test_procedural_skill_learning_survives_cold_start_restart(tmp_path: Path):
    # Session 1: Unfamiliar command solved by Groq -> distilled into SQLite
    m1, groq1, llm1, _, _ = _make_cold_start_mehek(
        tmp_path,
        groq_side_effect=GeminiTurnResult(
            text="",
            function_calls=[ToolCall(name="get_datetime", args={})],
            model_content={"usage": {"prompt_tokens": 30, "output_tokens": 10, "total_tokens": 40}},
        ),
    )
    r1 = m1.think("Please read the exact system calendar timestamp right now", speak=False)
    assert "current date and time" in r1.lower()
    assert groq1.generate_with_tools.call_count == 1
    llm1.generate_with_tools.assert_not_called()

    # Session 2: Cold-start restart -> semantically equivalent query executes locally with 0 API calls
    m2, groq2, llm2, ollama2, _ = _make_cold_start_mehek(tmp_path)
    r2 = m2.think("Please read the exact system calendar timestamp", speak=False)
    assert "current date and time" in r2.lower()
    groq2.generate_with_tools.assert_not_called()
    llm2.generate_with_tools.assert_not_called()
    ollama2.generate_with_tools.assert_not_called()


def test_sensitive_data_excluded_and_memory_deletion_works(tmp_path: Path):
    m, _, _, _, _ = _make_cold_start_mehek(tmp_path)
    m.think("My name is gsk_secret1234567890", speak=False)
    assert "name" not in m.memory_controller.inspect_memories()["profile"]

    m.think("I live in Kolkata.", speak=False)
    assert m.memory_controller.inspect_memories()["profile"].get("location") == "Kolkata"
    assert m.memory_controller.delete_memory("location") is True
    assert "location" not in m.memory_controller.inspect_memories()["profile"]
