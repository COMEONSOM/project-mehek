from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.llm import LLMClient
from services.automation.browser_controller import BrowserController
from services.automation.chrome_profiles import ChromeProfileManager
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine


def _setup_multi_profile_mehek(
    tmp_path: Path,
    info_cache: dict,
) -> tuple[Mehek, MagicMock, ChromeProfileManager]:
    local_state = tmp_path / "Local State"
    local_state.write_text(json.dumps({"profile": {"info_cache": info_cache}}), encoding="utf-8")

    profile_mgr = ChromeProfileManager(
        local_state_path=local_state,
        config_path=tmp_path / "browser_profiles.json",
    )
    browser_ctrl = BrowserController(profile_mgr)

    def _wrap(payload: dict) -> CommandResult:
        ok = bool(payload.get("success", False))
        return CommandResult(
            status=CommandStatus.SUCCESS if ok else CommandStatus.FAILED,
            message=str(payload.get("message", "")),
            data=payload,
        )

    registry = CommandRegistry()
    registry.register(
        "search_google",
        lambda args: _wrap(
            browser_ctrl.search_google(
                query=str(args.get("query", "")),
                profile_name=args.get("profile_name"),
            )
        ),
    )
    registry.register(
        "open_website",
        lambda args: _wrap(
            browser_ctrl.open_site(
                site_or_url=str(args.get("url", "")),
                profile_name=args.get("profile_name"),
            )
        ),
    )

    llm = MagicMock(spec=LLMClient)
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
    return mehek, llm, profile_mgr


def test_search_google_profile_selection_and_resumption_zero_gemini(tmp_path: Path) -> None:
    mehek, llm, profile_mgr = _setup_multi_profile_mehek(
        tmp_path,
        {
            "Default": {"name": "Somnath"},
            "Profile 1": {"name": "Work"},
        },
    )

    # Step 1: Original command triggers profile selection
    r1 = mehek.think("Search Google for Linear Programming", speak=False)
    assert "Multiple Chrome profiles found" in r1
    assert mehek._pending_action is not None
    assert mehek._pending_action.action_name == "search_google"
    assert mehek._pending_action.arguments == {"query": "Linear Programming"}
    llm.generate_with_tools.assert_not_called()

    # Step 2: Invalid selection preserves pending state and does NOT call Gemini
    r_invalid = mehek.think("NonExistentProfile", speak=False)
    assert "Could not uniquely match" in r_invalid
    assert mehek._pending_action is not None
    llm.generate_with_tools.assert_not_called()

    # Step 3: Exact profile selection resumes original search_google action
    with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
        "services.automation.chrome_profiles.subprocess.Popen"
    ) as mock_popen:
        r2 = mehek.think("Somnath (Default)", speak=False)

    assert "Searched Google for 'Linear Programming'" in r2
    mock_popen.assert_called_once_with(
        ["chrome.exe", "--profile-directory=Default", "https://www.google.com/search?q=Linear+Programming"],
        shell=False,
    )
    assert mehek._pending_action is None  # Pending state cleared after completion
    llm.generate_with_tools.assert_not_called()
    llm.chat.assert_not_called()


def test_website_commands_resume_after_profile_selection_zero_gemini(tmp_path: Path) -> None:
    mehek, llm, profile_mgr = _setup_multi_profile_mehek(
        tmp_path,
        {
            "Default": {"name": "Somnath"},
            "Profile 1": {"name": "Work"},
        },
    )

    for cmd, expected_url in (
        ("Open YouTube", "https://www.youtube.com"),
        ("Open WhatsApp", "https://web.whatsapp.com"),
        ("Open Instagram", "https://www.instagram.com"),
        ("Open Facebook", "https://www.facebook.com"),
    ):
        mehek.session_selected_profile = None
        r1 = mehek.think(cmd, speak=False)
        assert "Multiple Chrome profiles found" in r1
        with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
            "services.automation.chrome_profiles.subprocess.Popen"
        ) as mock_popen:
            r2 = mehek.think("Work (Profile 1)", speak=False)
        assert expected_url in r2
        mock_popen.assert_called_once_with(
            ["chrome.exe", "--profile-directory=Profile 1", expected_url],
            shell=False,
        )
        assert mehek._pending_action is None

    llm.generate_with_tools.assert_not_called()


def test_duplicate_display_names_handled_safely(tmp_path: Path) -> None:
    mehek, llm, profile_mgr = _setup_multi_profile_mehek(
        tmp_path,
        {
            "Default": {"name": "Somnath"},
            "Profile 1": {"name": "Somnath"},
        },
    )

    mehek.think("Open YouTube", speak=False)
    assert mehek._pending_action is not None

    # Ambiguous display name "Somnath" must NOT guess randomly
    r_ambig = mehek.think("Somnath", speak=False)
    assert "Could not uniquely match" in r_ambig
    assert mehek._pending_action is not None

    # Disambiguated "Somnath (Profile 1)" succeeds
    with patch.object(profile_mgr, "_find_chrome_executable", return_value="chrome.exe"), patch(
        "services.automation.chrome_profiles.subprocess.Popen"
    ) as mock_popen:
        r_ok = mehek.think("Somnath (Profile 1)", speak=False)
    assert "https://www.youtube.com" in r_ok
    mock_popen.assert_called_once_with(
        ["chrome.exe", "--profile-directory=Profile 1", "https://www.youtube.com"],
        shell=False,
    )
    assert mehek._pending_action is None
    llm.generate_with_tools.assert_not_called()


def test_pending_action_cancel_and_timeout(tmp_path: Path) -> None:
    mehek, llm, _ = _setup_multi_profile_mehek(
        tmp_path,
        {
            "Default": {"name": "Somnath"},
            "Profile 1": {"name": "Work"},
        },
    )

    # Cancel clears pending action without calling Gemini
    mehek.think("Open WhatsApp", speak=False)
    assert mehek._pending_action is not None
    r_cancel = mehek.think("cancel", speak=False)
    assert "Cancelled" in r_cancel
    assert mehek._pending_action is None
    llm.generate_with_tools.assert_not_called()

    # Timeout expires old pending action so it never executes accidentally
    mehek.think("Open Instagram", speak=False)
    assert mehek._pending_action is not None
    mehek.pending_action_timeout_seconds = 0.01
    time.sleep(0.02)

    llm.generate_with_tools.return_value = MagicMock(
        function_calls=[],
        text="Handled normally after timeout.",
        model_content=None,
    )
    r_after = mehek.think("Somnath (Default)", speak=False)
    assert mehek._pending_action is None
    assert "Handled normally after timeout." in r_after
    llm.generate_with_tools.assert_called_once()
