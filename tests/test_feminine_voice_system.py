# tests/test_feminine_voice_system.py
from __future__ import annotations

from pathlib import Path

from services.bridge.electron_bridge import ElectronBridge
from services.voice.tts_manager import OfflineTTSManager


def test_default_voice_is_feminine_and_discovers_real_voices(tmp_path: Path):
    cfg = tmp_path / "voice_settings.json"
    tts = OfflineTTSManager(config_path=cfg)
    caps = tts.describe_capabilities()
    voices = caps["voices"]
    assert len(voices) >= 1

    # Default must be a verified Female voice (never David/Mark)
    selected = tts.get_voice(caps["selected_voice_id"])
    assert selected is not None
    assert selected.gender == "Female"
    assert caps["english_available"] is True
    # Honest Bengali reporting when no Bengali voice is installed
    assert isinstance(caps["bengali_available"], bool)


def test_voice_selection_persistence_across_restart(tmp_path: Path):
    cfg = tmp_path / "voice_settings.json"
    tts1 = OfflineTTSManager(config_path=cfg)
    voices = tts1.list_voices()
    female_voices = [v for v in voices if v.gender == "Female"]
    assert len(female_voices) >= 2

    target = female_voices[1]
    tts1.configure(
        voice_id=target.id,
        speed=1.2,
        volume=80,
        enabled=True,
        auto_language_routing=True,
    )

    # Simulate restart by instantiating a new OfflineTTSManager reading the same config file
    tts2 = OfflineTTSManager(config_path=cfg)
    assert tts2.selected_voice_id == target.id
    assert tts2.voice_name == target.name
    assert tts2.speed == 1.2
    assert tts2.volume == 80


def test_language_segment_splitting_preserves_text():
    segs = OfflineTTSManager._split_language_segments(
        "Hello Somu, আমি মেহেক বলছি। How are you?"
    )
    assert len(segs) == 3
    assert segs[0] == ("en", "Hello Somu,")
    assert segs[1][0] == "bn"
    assert "আমি মেহেক বলছি" in segs[1][1]
    assert segs[2] == ("en", "How are you?")


def test_bridge_tts_preview_and_config_events(tmp_path: Path):
    events = []
    tts = OfflineTTSManager(config_path=tmp_path / "vs.json")
    bridge = ElectronBridge(tts=tts, emit_fn=events.append)

    # Mock tts.preview_voice so unit test does not block on audio hardware
    called = []
    tts.preview_voice = lambda vid, text="": called.append((vid, text)) or True  # type: ignore[method-assign]

    voices = tts.list_voices()
    bridge.handle_command({"type": "tts_config", "voice_id": voices[0].id, "speed": 1.1, "volume": 90})
    assert any(e.get("type") == "tts_config_updated" for e in events)

    bridge.handle_command({"type": "tts_preview", "voice_id": voices[0].id, "text": "Hello Somu, I am Mehek. How can I help you today?"})
    # Give daemon thread a brief moment
    import time
    time.sleep(0.15)
    assert any(c[0] == voices[0].id for c in called)
