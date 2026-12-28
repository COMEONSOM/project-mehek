# tests/test_environment_intelligence.py
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_model_manager import GroqModelManager
from services.ai.groq_provider import GroqProvider
from services.ai.llm import LLMClient
from services.ai.operating_mode import OperatingModeManager
from services.ai.provider import AIProviderManager, GeminiProvider, LocalAIProvider
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.automation.environment_discovery import (
    EnvironmentDiscoveryService,
    WallpaperCandidate,
)
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.memory.chroma_store import ChromaStore
from services.memory.memory_manager import MemoryManager
from services.memory.profile_memory import ProfileMemory
from services.nlu.engine import CommandUnderstandingEngine
from services.oblique.experience_memory import ObliqueExperienceMemory


def _make_agent(tmp_path: Path, *, registry: CommandRegistry | None = None):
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
    mock_groq.is_available.return_value = False
    mock_llm = MagicMock(spec=LLMClient)
    mock_llm.is_configured.return_value = False
    mock_ollama = MagicMock(spec=LocalAIProvider)
    mock_ollama.is_available.return_value = False

    pm = AIProviderManager(
        groq=mock_groq,
        primary=GeminiProvider(mock_llm),
        fallback=mock_ollama,
        budget=budget,
        model_manager=model_mgr,
        mode_manager=mode_mgr,
    )

    reg = registry or CommandRegistry()
    m = Mehek(
        voice_enabled=False,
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
    )
    return m, mock_groq, mock_llm


def test_spelling_and_bengali_nlu_tolerance():
    nlu = CommandUnderstandingEngine()
    assert nlu.parse("Change my wellpaper").intent.action == "wallpaper_discover"
    assert nlu.parse("আমার ওয়ালপেপার পাল্টাও").intent.action == "wallpaper_discover"
    assert nlu.parse("ওয়ালপেপার চেঞ্জ করতে চাই").intent.action == "wallpaper_discover"
    assert nlu.parse("Open settngs").intent.action == "open_settings_page"
    assert nlu.parse("সেটিংসটা খুলে দাও").intent.action == "open_settings_page"
    assert nlu.parse("আমার ব্লুটুথ অন করো").intent.action == "open_settings_page"
    assert nlu.parse("Make the screen brighter").intent.action == "adjust_brightness"


def test_environment_discovery_wallpapers_and_settings(tmp_path: Path):
    pic_dir = tmp_path / "Pictures"
    pic_dir.mkdir()
    (pic_dir / "ocean.jpg").write_bytes(b"fakejpg")
    (pic_dir / "forest.png").write_bytes(b"fakepng")
    (pic_dir / "notes.pdf").write_bytes(b"notanimage")

    env = EnvironmentDiscoveryService(cache_path=tmp_path / "env.json")
    cands = env.discover_wallpaper_images(search_dirs=[pic_dir, tmp_path / "Missing"])
    names = {c.filename for c in cands}
    assert names == {"ocean.jpg", "forest.png"}
    assert "notes.pdf" not in names

    # Invalid image format rejected cleanly
    bad = env.set_wallpaper_verified(str(pic_dir / "notes.pdf"))
    assert bad["success"] is False
    assert bad["verified"] is False

    # Settings destination resolution
    assert env.resolve_settings_destination("bluetooth").uri == "ms-settings:bluetooth"
    assert env.resolve_settings_destination("personalization").uri == "ms-settings:personalization-background"


def test_wallpaper_workflow_selection_confirmation_and_supersession(tmp_path: Path):
    reg = CommandRegistry()
    applied_paths = []
    reg.register(
        "apply_wallpaper",
        lambda args: (
            applied_paths.append(args.get("image_path")),
            CommandResult(CommandStatus.SUCCESS, f"Desktop wallpaper updated and verified ({Path(args['image_path']).name})."),
        )[1],
        requires_confirmation=True,
    )
    reg.register("launch_application", lambda args: CommandResult(CommandStatus.SUCCESS, f"Launched {args.get('app_name')}."))
    reg.register("open_settings_page", lambda args: CommandResult(CommandStatus.SUCCESS, f"Opened {args.get('target')}.", data={"destination_key": "bluetooth"}))

    m, mock_groq, mock_llm = _make_agent(tmp_path, registry=reg)

    fake_cands = [
        WallpaperCandidate(1, "sunrise.jpg", str(tmp_path / "sunrise.jpg"), "pictures", 100, "2026-01-01"),
        WallpaperCandidate(2, "mountains.png", str(tmp_path / "mountains.png"), "desktop", 200, "2026-01-02"),
    ]
    with patch("services.automation.environment_discovery.get_environment_discovery") as mock_get:
        mock_env = MagicMock()
        mock_env.discover_wallpaper_images.return_value = fake_cands
        mock_get.return_value = mock_env

        r1 = m.think("Change my wellpaper", speak=False)
        assert "2 image(s)" in r1
        assert "mountains.png" in r1

        r2 = m.think("Select the second one", speak=False)
        assert "mountains.png" in r2
        assert "apply" in r2.lower()

        r3 = m.think("Yes, apply it", speak=False)
        assert "verified" in r3.lower()
        assert applied_paths == [str(tmp_path / "mountains.png")]

        # New explicit command supersedes pending wallpaper selection
        _ = m.think("Change my wallpaper", speak=False)
        r4 = m.think("Open PowerShell", speak=False)
        assert "powershell" in r4.lower()
        assert m._pending_action is None

    # Bluetooth settings + pronoun follow-up ("Turn it on")
    r_bt = m.think("Open Bluetooth settings", speak=False)
    assert "bluetooth" in r_bt.lower()
    r_on = m.think("Turn it on", speak=False)
    assert "bluetooth" in r_on.lower()

    mock_groq.generate_with_tools.assert_not_called()
    mock_llm.generate_with_tools.assert_not_called()


def test_phase12_full_name_preferred_name_and_education_cold_start(tmp_path: Path):
    m1, groq1, llm1 = _make_agent(tmp_path)
    m1.think("You can call me Somu.", speak=False)
    m1.think("My full name is SOMNATH BANERJEE. I am currently pursuing MBA in Calcutta University.", speak=False)

    # Cold-start restart
    m2, groq2, llm2 = _make_agent(tmp_path)
    assert "somnath banerjee" in m2.think("What is my name?", speak=False).lower()
    assert "somnath banerjee" in m2.think("My full name?", speak=False).lower()
    assert "somu" in m2.think("What should you call me?", speak=False).lower()
    edu_ans = m2.think("What am I studying?", speak=False).lower()
    assert "mba" in edu_ans
    assert "calcutta university" in edu_ans

    groq1.generate_with_tools.assert_not_called()
    llm1.generate_with_tools.assert_not_called()
    groq2.generate_with_tools.assert_not_called()
    llm2.generate_with_tools.assert_not_called()
