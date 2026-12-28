from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.groq_provider import GroqProvider
from services.ai.llm import LLMClient
from services.ai.provider import AIProviderManager, GeminiProvider
from services.automation.browser_controller import BrowserController
from services.automation.chrome_profiles import ChromeProfileManager
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.automation.file_manager import FileManager
from services.automation.shell_controller import ShellController
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.nlu.context import ConversationContextManager
from services.nlu.engine import CommandUnderstandingEngine
from services.nlu.registry import EntityRegistry


def _build_reported_stack(tmp_path: Path):
    local_state = tmp_path / "Local State"
    local_state.write_text(
        json.dumps(
            {
                "profile": {
                    "info_cache": {
                        "Default": {"name": "Somnath"},
                        "Profile 1": {"name": "Work"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    profile_mgr = ChromeProfileManager(
        local_state_path=local_state,
        config_path=tmp_path / "browser_profiles.json",
    )
    browser_ctrl = BrowserController(profile_mgr)
    shell_ctrl = ShellController()
    file_mgr = FileManager()

    docs = tmp_path / "Downloads"
    docs.mkdir()
    (docs / "latest_notes.pdf").write_bytes(b"%PDF-1.4")

    launched_apps: list[str] = []

    def _wrap(payload: dict) -> CommandResult:
        ok = bool(payload.get("success", False))
        return CommandResult(
            status=CommandStatus.SUCCESS if ok else CommandStatus.FAILED,
            message=str(payload.get("message", "")),
            data=payload,
        )

    registry = CommandRegistry()
    registry.register(
        "open_website",
        lambda args: _wrap(
            browser_ctrl.open_site(
                site_or_url=str(args.get("url", "")),
                profile_name=args.get("profile_name"),
                browser=args.get("browser"),
            )
        ),
    )
    registry.register(
        "search_web",
        lambda args: _wrap(
            browser_ctrl.search_web(
                query=str(args.get("query", "")),
                search_provider=str(args.get("search_provider", "google")),
                browser=args.get("browser"),
                profile_name=args.get("profile_name"),
            )
        ),
    )
    registry.register(
        "launch_application",
        lambda args: launched_apps.append(str(args["app_name"]))
        or CommandResult(CommandStatus.SUCCESS, f"Launched {args['app_name']}.", args),
    )
    registry.register(
        "search_pdfs",
        lambda args: _wrap(
            file_mgr.search_documents(
                extension=".pdf",
                folder=str(docs),
                sort_by_recent=True,
                latest_only=True,
            )
        ),
    )
    registry.register(
        "run_diagnostic",
        lambda args: _wrap(shell_ctrl.run_diagnostic(preset_name=str(args.get("preset_name", "")))),
    )

    groq = MagicMock(spec=GroqProvider)
    llm = MagicMock(spec=LLMClient)
    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(tmp_path / "pers", capture=capture, analytics=analytics)
    budget = UsageBudgetTracker(tmp_path / "budget.json")
    nlu = CommandUnderstandingEngine(
        registry=EntityRegistry(tmp_path / "er.json"),
        context_manager=ConversationContextManager(),
    )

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
    )
    return mehek, groq, llm, profile_mgr, launched_apps


def test_reported_conversation_tests_a_through_j_zero_cloud_calls(tmp_path: Path) -> None:
    mehek, groq, llm, profile_mgr, launched_apps = _build_reported_stack(tmp_path)

    # TEST A: "hi" -> Oblique AI greeting
    r_a = mehek.think("hi", speak=False)
    assert "help" in r_a.lower()

    # TEST B: "open whatsapp" -> asks for Chrome profile
    r_b = mehek.think("open whatsapp", speak=False)
    assert "Multiple Chrome profiles found" in r_b
    assert mehek._pending_action is not None

    # TEST C: "Somnath (Default)" -> resumes WhatsApp with Default profile
    with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
        "services.automation.chrome_profiles.subprocess.Popen"
    ) as mock_popen:
        r_c = mehek.think("Somnath (Default)", speak=False)
    assert "https://web.whatsapp.com" in r_c
    mock_popen.assert_called_with(
        ["chrome.exe", "--profile-directory=Default", "https://web.whatsapp.com"],
        shell=False,
    )

    # TEST D: "open in bing" -> preserves whatsapp AND Default profile (never asks profile again!)
    with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
        "services.automation.chrome_profiles.subprocess.Popen"
    ) as mock_popen:
        r_d = mehek.think("open in bing", speak=False)
    assert "Searched Bing for 'whatsapp'" in r_d
    mock_popen.assert_called_with(
        ["chrome.exe", "--profile-directory=Default", "https://www.bing.com/search?q=whatsapp"],
        shell=False,
    )

    # TEST E: "open whatsapp web" -> reuses Default profile without asking again!
    with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
        "services.automation.chrome_profiles.subprocess.Popen"
    ) as mock_popen:
        r_e = mehek.think("open whatsapp web", speak=False)
    assert "https://web.whatsapp.com" in r_e
    assert "Multiple Chrome profiles found" not in r_e

    # TEST F: "open in bing not in chrome" -> clarifies browser, does NOT ask for Chrome profile
    r_f = mehek.think("open in bing not in chrome", speak=False)
    assert "which browser" in r_f.lower()
    assert "Multiple Chrome profiles found" not in r_f

    # TEST G: "open powershell" even while a Chrome profile selection is pending!
    mehek.session_selected_profile = None
    mehek.think("open youtube", speak=False)  # triggers pending profile selection
    assert mehek._pending_action is not None
    r_g = mehek.think("open powershell", speak=False)
    assert "powershell" in r_g.lower()
    assert launched_apps == ["powershell"]
    assert mehek._pending_action is None

    # TEST H: "Find my latest PDF"
    r_h = mehek.think("Find my latest PDF", speak=False)
    assert "latest_notes.pdf" in r_h

    # TEST I: "Check my Python version"
    r_i = mehek.think("Check my Python version", speak=False)
    assert "Python" in r_i

    # TEST J: "totally dumb you are" even while pending profile selection -> recovers gracefully
    mehek.think("open youtube", speak=False)
    assert mehek._pending_action is not None
    r_j = mehek.think("totally dumb you are", speak=False)
    assert "Multiple Chrome profiles found" not in r_j
    assert "Could not uniquely match" not in r_j
    assert mehek._pending_action is None

    # Zero Groq and Zero Gemini calls across ALL 10 tests!
    groq.generate_with_tools.assert_not_called()
    llm.generate_with_tools.assert_not_called()


def test_numeric_chrome_profile_selection(tmp_path: Path) -> None:
    mehek, groq, llm, profile_mgr, _ = _build_reported_stack(tmp_path)
    mehek.think("open whatsapp", speak=False)
    with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
        "services.automation.chrome_profiles.subprocess.Popen"
    ) as mock_popen:
        reply = mehek.think("1", speak=False)
    assert "https://web.whatsapp.com" in reply
    mock_popen.assert_called_with(
        ["chrome.exe", "--profile-directory=Default", "https://web.whatsapp.com"],
        shell=False,
    )
    groq.generate_with_tools.assert_not_called()
    llm.generate_with_tools.assert_not_called()
