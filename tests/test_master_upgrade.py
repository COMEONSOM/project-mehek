from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.llm import GeminiConnectionError, LLMClient
from services.ai.provider import AIProviderManager, GeminiProvider, LocalAIProvider
from services.automation.browser_controller import SUPPORTED_WEBSITES, BrowserController
from services.automation.chrome_profiles import ChromeProfileManager
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus, build_default_registry
from services.automation.fast_commands import FastCommandMatcher
from services.automation.file_manager import FileManager
from services.automation.shell_controller import RiskLevel, ShellController
from services.automation.windows_controller import WindowsController
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.voice.speech_to_text import SpeechToText


def test_chrome_profile_discovery_aliases_and_no_random_selection(tmp_path: Path) -> None:
    local_state = tmp_path / "Local State"
    local_state.write_text(
        json.dumps(
            {
                "profile": {
                    "info_cache": {
                        "Default": {"name": "Somu Personal", "gaia_name": "Somu"},
                        "Profile 1": {"name": "Openroot Work", "gaia_name": "Work"},
                        "Profile 2": {"name": "MBA University", "gaia_name": "Uni"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    mgr = ChromeProfileManager(
        local_state_path=local_state,
        config_path=tmp_path / "browser_profiles.json",
    )
    profiles = mgr.discover_profiles()
    assert len(profiles) == 3

    mgr.set_alias("personal", "Default")
    mgr.set_alias("work", "Profile 1")
    mgr.set_alias("university", "Profile 2")

    res_personal = mgr.resolve_profile("Personal")
    assert res_personal.resolved and res_personal.profile.directory == "Default"

    res_unknown = mgr.resolve_profile("Gaming")
    assert not res_unknown.resolved and res_unknown.needs_selection

    # Multiple profiles and no default -> must ask, never pick randomly
    res_unspecified = mgr.resolve_profile(None)
    assert not res_unspecified.resolved and res_unspecified.needs_selection


def test_browser_websites_and_youtube_search_encoding(tmp_path: Path) -> None:
    assert "whatsapp web" in SUPPORTED_WEBSITES
    assert "google ai studio" in SUPPORTED_WEBSITES

    matcher = FastCommandMatcher()
    m1 = matcher.match("Open WhatsApp using Personal profile")
    assert m1 is not None
    assert m1.action_name == "open_website"
    assert m1.arguments == {"url": "https://web.whatsapp.com", "profile_name": "Personal"}

    m2 = matcher.match("Search YouTube for Python tutorials")
    assert m2 is not None
    assert m2.action_name == "search_youtube"
    assert m2.arguments == {"query": "Python tutorials"}

    ctrl = BrowserController(ChromeProfileManager(local_state_path=tmp_path / "none", config_path=tmp_path / "bp.json"))
    with patch("services.automation.chrome_profiles.subprocess.Popen"), patch("webbrowser.open"):
        res = ctrl.search_youtube("Python tutorials & ML")
    assert res["success"] is True
    assert res["url"] == "https://www.youtube.com/results?search_query=Python+tutorials+%26+ML"


def test_windows_controller_diagnostics_and_confirmations() -> None:
    win = WindowsController()
    assert win.get_datetime()["success"] is True
    assert win.get_ram_usage()["success"] is True
    assert win.get_cpu_info()["logical_cores"] >= 1
    assert win.get_disk_space("C:\\")["success"] is True
    assert win.get_battery_status()["success"] is True

    registry = build_default_registry()
    assert registry.execute("lock_workstation", {}).status == CommandStatus.PENDING_CONFIRMATION
    assert registry.execute("change_wallpaper", {"image_path": "x.png"}).status == CommandStatus.PENDING_CONFIRMATION


def test_file_manager_and_zip_slip_guard(tmp_path: Path) -> None:
    fm = FileManager()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "mba_finance.pdf").write_bytes(b"%PDF-1.4")
    (docs / "dup1.txt").write_text("identical", encoding="utf-8")
    (docs / "dup2.txt").write_text("identical", encoding="utf-8")

    pdf_res = fm.search_documents("mba", extension=".pdf", folder=str(docs))
    assert len(pdf_res["matches"]) == 1

    dup_res = fm.find_duplicates(folder=str(docs))
    assert len(dup_res["duplicates"]) == 1

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", "blocked")
    ext_res = fm.extract_zip(str(bad_zip), str(tmp_path / "out"))
    assert ext_res["success"] is False
    assert "Blocked unsafe ZIP entry" in ext_res["message"]


def test_shell_controller_risk_classification_and_diagnostic() -> None:
    sc = ShellController()
    assert sc.classify_risk("python --version") == RiskLevel.LOW
    assert sc.classify_risk("pip install requests") == RiskLevel.MEDIUM
    assert sc.classify_risk("Remove-Item C:\\temp -Recurse") == RiskLevel.HIGH

    blocked = sc.run_approved_powershell("del /f /q secret.txt", confirmed=False)
    assert blocked["success"] is False
    assert blocked["requires_confirmation"] is True

    py_ver = sc.run_diagnostic("python_version")
    assert py_ver["success"] is True
    assert "Python" in py_ver["stdout"]


def test_zero_cost_budget_and_local_fallback_provider(tmp_path: Path) -> None:
    budget = UsageBudgetTracker(tmp_path / "budget.json", daily_request_limit=1, gemini_enabled=True)
    primary_llm = MagicMock(spec=LLMClient)
    primary_llm.generate_with_tools.side_effect = GeminiConnectionError("Offline")

    fallback = MagicMock(spec=LocalAIProvider)
    fallback.name = "ollama"
    fallback.is_available.return_value = True
    fallback.chat.return_value = "Local fallback response."

    from services.ai.llm import GeminiTurnResult

    fallback.generate_with_tools.return_value = GeminiTurnResult(
        text="Handled by local fallback.",
        latency_ms=30.0,
        model="qwen3:8b",
    )

    from services.ai.groq_provider import GroqProvider

    groq_disabled = MagicMock(spec=GroqProvider)
    groq_disabled.is_available.return_value = False

    mgr = AIProviderManager(
        groq=groq_disabled,
        primary=GeminiProvider(primary_llm),
        fallback=fallback,
        budget=budget,
        local_fallback_enabled=True,
    )
    res = mgr.generate_with_tools([{"role": "user", "content": "Explain simplex method"}])
    assert res.provider_used == "ollama"
    assert res.fallback_used is True
    assert "local fallback" in res.turn.text.lower()

    # Budget limit enforcement
    budget.record_request(prompt_tokens=10, output_tokens=20)
    allowed, reason = budget.can_use_gemini()
    assert not allowed
    assert "budget" in reason.lower()


def test_custom_workflow_proposal_approval_and_fast_execution(tmp_path: Path) -> None:
    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(tmp_path / "pers", capture=capture, analytics=analytics)

    proposal = pers.propose_custom_workflow(
        trigger="start study mode",
        steps=[
            {"action": "open_website", "arguments": {"url": "youtube"}},
            {"action": "open_folder", "arguments": {"folder": "documents"}},
        ],
    )
    assert proposal.status == "pending"
    pers.approve_proposal(proposal.proposal_id)

    executed: list[str] = []
    registry = CommandRegistry()
    registry.register(
        "open_website",
        lambda args: (executed.append(f"site:{args['url']}") or CommandResult(CommandStatus.SUCCESS, "Opened YouTube.", {})),
    )
    registry.register(
        "open_folder",
        lambda args: (executed.append(f"folder:{args['folder']}") or CommandResult(CommandStatus.SUCCESS, "Opened Documents.", {})),
    )

    llm = MagicMock(spec=LLMClient)
    mehek = Mehek(
        voice_enabled=False,
        llm=llm,
        registry=registry,
        capture=capture,
        analytics=analytics,
        personalization=pers,
    )
    reply = mehek.think("start study mode", speak=False)
    assert "Opened YouTube." in reply
    assert "Opened Documents." in reply
    assert executed == ["site:youtube", "folder:documents"]
    llm.generate_with_tools.assert_not_called()


def test_voice_offline_language_assessment() -> None:
    en_info = SpeechToText.get_language_support_info("en")
    bn_info = SpeechToText.get_language_support_info("bn")
    assert en_info["offline_supported"] is True
    assert bn_info["offline_supported"] is True
    assert "base" in bn_info["note"]
