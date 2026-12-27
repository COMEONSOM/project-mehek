from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from core.orchestrator import Mehek
from services.ai.budget import UsageBudgetTracker
from services.ai.llm import LLMClient
from services.automation.commands import CommandRegistry, CommandResult, CommandStatus
from services.behaviour.analytics import BehaviouralAnalytics
from services.behaviour.capture import BehaviouralCaptureEngine
from services.behaviour.personalization import PersonalizationEngine
from services.bridge.electron_bridge import ElectronBridge
from services.voice.setup_wizard import VoiceSetupWizard
from services.voice.tts_manager import OfflineTTSManager


def test_voice_setup_wizard_selects_multilingual_model_and_evaluates_bengali() -> None:
    wizard = VoiceSetupWizard()
    report = wizard.inspect()
    assert not report.whisper_model.endswith(".en")
    assert report.whisper_model in {"base", "small", "medium"}
    assert report.tts_capabilities["english_available"] is True
    assert "bengali_note" in report.tts_capabilities
    assert "supported" in report.bengali_tts_evaluation


def test_offline_tts_manager_lists_voices_and_configures() -> None:
    tts = OfflineTTSManager()
    voices = tts.list_voices()
    assert len(voices) >= 1
    cfg = tts.configure(voice_name=voices[0].name, speed=1.2, volume=85)
    assert cfg["volume"] == 85
    assert cfg["rate"] == 1


def test_electron_bridge_text_and_missing_mic_and_duplicate_prevention(tmp_path: Path) -> None:
    events: list[dict] = []
    registry = CommandRegistry()
    registry.register(
        "open_chrome",
        lambda args: CommandResult(status=CommandStatus.SUCCESS, message="Opened Chrome.", data={}),
    )
    capture = BehaviouralCaptureEngine(tmp_path / "b.db")
    analytics = BehaviouralAnalytics(capture)
    pers = PersonalizationEngine(tmp_path / "p", capture=capture, analytics=analytics)
    mehek = Mehek(
        voice_enabled=False,
        llm=MagicMock(spec=LLMClient),
        budget=UsageBudgetTracker(tmp_path / "budget.json"),
        registry=registry,
        capture=capture,
        analytics=analytics,
        personalization=pers,
    )

    mock_tts = MagicMock(spec=OfflineTTSManager)
    mock_tts.describe_capabilities.return_value = {
        "voices": [],
        "selected_voice": "",
        "rate": 0,
        "volume": 100,
        "english_available": True,
        "bengali_available": False,
        "bengali_note": "No Bengali voice.",
    }
    mock_wizard = MagicMock(spec=VoiceSetupWizard)
    mock_wizard.inspect_microphones.return_value = (False, [])

    bridge = ElectronBridge(
        orchestrator=mehek,
        tts=mock_tts,
        wizard=mock_wizard,
        emit_fn=events.append,
    )

    # 1. Text command works synchronously via _run_text_turn
    bridge._run_text_turn("Open Chrome", speak_reply=False)
    assert any(e.get("type") == "assistant_response" and e.get("text") == "Opened Chrome." for e in events)

    # 2. Missing microphone transitions cleanly to microphone_unavailable
    bridge.handle_command({"type": "voice_start"})
    assert any(e.get("type") == "voice_state" and e.get("state") == "microphone_unavailable" for e in events)

    # 3. Duplicate transcript prevention
    mock_stt = MagicMock()
    mock_stt.transcribe.return_value = "Open Chrome"
    bridge._stt = mock_stt
    audio = np.zeros(16000, dtype=np.float32)

    bridge.tts_enabled = False
    bridge._process_audio_utterance(audio, return_to_listening=False)
    bridge._process_audio_utterance(audio, return_to_listening=False)

    transcriptions = [e for e in events if e.get("type") == "transcription"]
    assert len(transcriptions) == 1
