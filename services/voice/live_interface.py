# services/voice/live_interface.py
"""
Modular Voice & Gemini Live API Interface Preparation.

Defines clean, transport-agnostic interfaces for voice input, voice output,
and future real-time bidirectional audio streaming via Google's Gemini Live API
and Electron + React desktop UI integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol


class VoiceInputPort(Protocol):
    """Abstract interface for capturing user speech or text transcripts."""

    def listen_once(self) -> str:
        ...


class VoiceOutputPort(Protocol):
    """Abstract interface for speaking assistant responses."""

    def speak(self, text: str) -> None:
        ...

    def stop(self) -> None:
        ...


@dataclass
class GeminiLiveConfig:
    """Configuration for future Gemini Live API real-time audio sessions."""

    model: str = "gemini-3.8-flash"
    response_modality: str = "AUDIO"
    voice_name: str = "Aoede"
    sample_rate_hz: int = 16000
    enable_barge_in: bool = True


class GeminiLiveSessionInterface:
    """
    Prepared interface for real-time voice communication with Gemini Live API.

    When Electron + React UI or live audio streaming is connected, implement
    `connect()`, `send_audio_chunk()`, and `close()` against `client.aio.live.connect(...)`.
    """

    def __init__(
        self,
        config: Optional[GeminiLiveConfig] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
        on_tool_call: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ) -> None:
        self.config = config or GeminiLiveConfig()
        self.on_transcript = on_transcript
        self.on_tool_call = on_tool_call
        self.connected = False

    def describe_capabilities(self) -> Dict[str, Any]:
        return {
            "provider": "google-gemini-live",
            "model": self.config.model,
            "modality": self.config.response_modality,
            "sample_rate_hz": self.config.sample_rate_hz,
            "barge_in": self.config.enable_barge_in,
            "connected": self.connected,
        }
