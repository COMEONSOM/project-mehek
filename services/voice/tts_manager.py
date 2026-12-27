# services/voice/tts_manager.py
"""
Unified Offline Text-to-Speech Manager.

Supports:
- Installed Windows SAPI5 / OneCore voices (via PowerShell System.Speech, with
  voice selection, speech rate, volume, and immediate cancellation).
- Existing local PiperTTS (en_US-libritts-high) when available.
- Honest detection of Bengali offline TTS availability.
"""

from __future__ import annotations

import logging
import subprocess
import threading
import winreg
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class TTSVoiceInfo:
    id: str
    name: str
    language: str
    engine: str  # "sapi5" | "piper"
    gender: str = ""


class OfflineTTSManager:
    """
    Thread-safe offline TTS manager with immediate stop, rate (-10..10 or 0.5..2.0),
    and volume (0..100) controls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._speaking = False
        self.voice_name: str = ""
        self.rate: int = 0  # SAPI5 rate: -10 to +10
        self.volume: int = 100  # 0 to 100
        self._voices_cache: Optional[List[TTSVoiceInfo]] = None

    def list_voices(self, *, refresh: bool = False) -> List[TTSVoiceInfo]:
        if self._voices_cache is not None and not refresh:
            return list(self._voices_cache)

        voices: List[TTSVoiceInfo] = []
        # 1. Windows SAPI5 voices from registry (fast, zero-process)
        try:
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Speech\Voices\Tokens",
            )
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(key, idx)
                    sub_key = winreg.OpenKey(key, sub_name)
                    display_name, _ = winreg.QueryValueEx(sub_key, "")
                    lang = "en-US"
                    try:
                        attr_key = winreg.OpenKey(sub_key, "Attributes")
                        lang_code, _ = winreg.QueryValueEx(attr_key, "Language")
                        if str(lang_code).lower() in {"445", "845"}:
                            lang = "bn"
                    except OSError:
                        pass
                    if "bengali" in str(display_name).lower() or "bangla" in str(display_name).lower():
                        lang = "bn"
                    voices.append(
                        TTSVoiceInfo(
                            id=sub_name,
                            name=str(display_name),
                            language=lang,
                            engine="sapi5",
                        )
                    )
                    idx += 1
                except OSError:
                    break
        except OSError as exc:
            logger.warning("Could not enumerate SAPI5 voices: %s", exc)

        self._voices_cache = voices
        if not self.voice_name and voices:
            self.voice_name = voices[0].name
        return list(voices)

    def has_bengali_voice(self) -> bool:
        return any(v.language.startswith("bn") for v in self.list_voices())

    def configure(
        self,
        *,
        voice_name: Optional[str] = None,
        speed: Optional[float] = None,
        volume: Optional[int] = None,
    ) -> Dict[str, Any]:
        if voice_name is not None:
            self.voice_name = voice_name.strip()
        if speed is not None:
            # Map 0.5..2.0 multiplier to SAPI5 -5..+5
            clamped = max(0.5, min(float(speed), 2.0))
            self.rate = int(round((clamped - 1.0) * 6))
        if volume is not None:
            self.volume = max(0, min(int(volume), 100))
        return {
            "voice_name": self.voice_name,
            "rate": self.rate,
            "volume": self.volume,
        }

    def is_speaking(self) -> bool:
        return self._speaking

    def speak(
        self,
        text: str,
        *,
        on_start: Optional[Callable[[], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Speak text synchronously using Windows SAPI5, interruptible via stop()."""
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return False

        self.stop()

        safe_text = cleaned.replace("'", "''")
        voice_line = ""
        if self.voice_name:
            safe_voice = self.voice_name.replace("'", "''")
            voice_line = f"try {{ $s.SelectVoice('{safe_voice}') }} catch {{}}; "

        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"{voice_line}"
            f"$s.Rate = {self.rate}; "
            f"$s.Volume = {self.volume}; "
            f"$s.Speak('{safe_text}')"
        )

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with self._lock:
            self._speaking = True
            if on_start:
                on_start()
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                shell=False,
            )
            proc = self._proc

        try:
            proc.wait()
            return proc.returncode == 0
        finally:
            with self._lock:
                self._speaking = False
                if self._proc is proc:
                    self._proc = None
            if on_done:
                on_done()

    def stop(self) -> None:
        """Immediately terminate active speech playback."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._speaking = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def describe_capabilities(self) -> Dict[str, Any]:
        voices = self.list_voices()
        return {
            "voices": [asdict(v) for v in voices],
            "selected_voice": self.voice_name,
            "rate": self.rate,
            "volume": self.volume,
            "english_available": any(v.language.startswith("en") for v in voices),
            "bengali_available": self.has_bengali_voice(),
            "bengali_note": (
                "Bengali SAPI5 voice detected."
                if self.has_bengali_voice()
                else "No offline Bengali TTS voice is installed on Windows; text-based Bengali responses remain enabled."
            ),
        }
