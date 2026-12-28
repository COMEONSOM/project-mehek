# services/voice/tts_manager.py
"""
Unified Offline Text-to-Speech Manager with Feminine Multi-Voice Selection.

Supports:
- Local Piper Neural TTS (en_US-libritts-high.onnx with F0-verified feminine
  speaker presets + any installed .onnx voice models).
- Installed Windows SAPI5 voices (via registry + Attributes/Gender metadata,
  executed through System.Speech with rate, volume, and immediate stop).
- Persistent voice configuration across restarts.
- Language-aware segment routing (English vs Bengali Unicode).
- Honest detection of Bengali offline TTS availability.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import wave
import winreg
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import winsound

from configs.settings import settings

logger = logging.getLogger(__name__)

_BENGALI_RUN_RE = re.compile(r"([\u0980-\u09FF][\u0980-\u09FF\s,।?!.\-0-9]*)")

# F0-verified feminine speakers in bundled piper/espeak-ng-data/voices/en_US-libritts-high.onnx
_PIPER_LIBRITTS_FEMININE_PRESETS: List[Tuple[int, str, str]] = [
    (4, "Mehek — Soft & Natural", "Soft & Natural Female"),
    (9, "Mehek — Friendly & Warm", "Friendly Female"),
    (13, "Mehek — Modern AI", "Modern AI Female"),
    (10, "Mehek — Calm Alto", "Additional Available Female"),
]


@dataclass
class TTSVoiceInfo:
    id: str
    name: str
    language: str
    engine: str  # "piper" | "sapi5"
    gender: str = "Unverified"
    style: str = "Standard"
    offline: bool = True
    supports_english: bool = True
    supports_bengali: bool = False
    speaker_id: Optional[int] = None


class OfflineTTSManager:
    """
    Thread-safe offline TTS manager with feminine voice presets, preview playback,
    immediate stop, speed (0.6..1.8x), volume (0..100%), and persistence.
    """

    def __init__(
        self,
        *,
        config_path: Optional[Path] = None,
        piper_dir: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._speaking = False
        self._stop_requested = False

        self.config_path = config_path or (
            settings.personalization_dir / "voice_settings.json"
        )
        self.piper_dir = (piper_dir or Path("piper")).resolve()
        self.tts_out_dir = (settings.data_root / "tts").resolve()
        self.tts_out_dir.mkdir(parents=True, exist_ok=True)

        self.selected_voice_id: str = ""
        self.voice_name: str = ""
        self.bengali_voice_id: str = ""
        self.speed: float = 1.0
        self.rate: int = 0  # SAPI5 rate: -10 to +10
        self.volume: int = 100  # 0 to 100
        self.enabled: bool = True
        self.language: str = "en"
        self.auto_language_routing: bool = True
        self._voices_cache: Optional[List[TTSVoiceInfo]] = None

        self._load_config()
        self.list_voices()

    def _load_config(self) -> None:
        if not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.selected_voice_id = str(data.get("selected_voice_id") or "")
            self.voice_name = str(data.get("voice_name") or "")
            self.bengali_voice_id = str(data.get("bengali_voice_id") or "")
            self.speed = max(0.5, min(float(data.get("speed", 1.0)), 2.0))
            self.rate = int(round((self.speed - 1.0) * 6))
            self.volume = max(0, min(int(data.get("volume", 100)), 100))
            self.enabled = bool(data.get("enabled", True))
            self.language = str(data.get("language") or "en")
            self.auto_language_routing = bool(data.get("auto_language_routing", True))
        except Exception as exc:
            logger.warning("Could not load voice_settings.json: %s", exc)

    def _save_config(self) -> None:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "selected_voice_id": self.selected_voice_id,
                "voice_name": self.voice_name,
                "bengali_voice_id": self.bengali_voice_id,
                "speed": self.speed,
                "volume": self.volume,
                "enabled": self.enabled,
                "language": self.language,
                "auto_language_routing": self.auto_language_routing,
            }
            self.config_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not save voice_settings.json: %s", exc)

    def list_voices(self, *, refresh: bool = False) -> List[TTSVoiceInfo]:
        if self._voices_cache is not None and not refresh:
            return list(self._voices_cache)

        voices: List[TTSVoiceInfo] = []

        # 1. Local Piper Neural TTS voices (offline, no cloud API)
        piper_exe = self.piper_dir / "piper.exe"
        voices_dir = self.piper_dir / "espeak-ng-data" / "voices"
        libritts_model = voices_dir / "en_US-libritts-high.onnx"
        if piper_exe.exists() and libritts_model.exists():
            for sid, disp_name, style in _PIPER_LIBRITTS_FEMININE_PRESETS:
                voices.append(
                    TTSVoiceInfo(
                        id=f"piper:libritts:{sid}",
                        name=disp_name,
                        language="en-US",
                        engine="piper",
                        gender="Female",
                        style=style,
                        offline=True,
                        supports_english=True,
                        supports_bengali=False,
                        speaker_id=sid,
                    )
                )

        # Scan any additional .onnx models (e.g. bn_BD-* if user installs one)
        if piper_exe.exists() and voices_dir.exists():
            for onnx in sorted(voices_dir.glob("*.onnx")):
                if onnx.name == "en_US-libritts-high.onnx":
                    continue
                stem = onnx.stem
                is_bn = stem.lower().startswith("bn")
                voices.append(
                    TTSVoiceInfo(
                        id=f"piper:{stem}",
                        name=f"Piper {stem}",
                        language="bn" if is_bn else "en-US",
                        engine="piper",
                        gender="Unverified",
                        style="Additional Offline Neural",
                        offline=True,
                        supports_english=not is_bn,
                        supports_bengali=is_bn,
                    )
                )

        # 2. Windows SAPI5 voices from registry with verified Attributes\Gender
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
                    gender = "Unverified"
                    try:
                        attr_key = winreg.OpenKey(sub_key, "Attributes")
                        try:
                            lang_code, _ = winreg.QueryValueEx(attr_key, "Language")
                            if str(lang_code).lower() in {"445", "845"}:
                                lang = "bn"
                        except OSError:
                            pass
                        try:
                            g_val, _ = winreg.QueryValueEx(attr_key, "Gender")
                            if str(g_val).strip():
                                gender = str(g_val).strip().capitalize()
                        except OSError:
                            pass
                    except OSError:
                        pass

                    disp_str = str(display_name)
                    if "bengali" in disp_str.lower() or "bangla" in disp_str.lower():
                        lang = "bn"

                    style = (
                        "Professional Female"
                        if gender == "Female"
                        else ("Installed Male Voice" if gender == "Male" else "Installed SAPI5 Voice")
                    )
                    voices.append(
                        TTSVoiceInfo(
                            id=f"sapi5:{sub_name}",
                            name=disp_str,
                            language=lang,
                            engine="sapi5",
                            gender=gender,
                            style=style,
                            offline=True,
                            supports_english=not lang.startswith("bn"),
                            supports_bengali=lang.startswith("bn"),
                        )
                    )
                    idx += 1
                except OSError:
                    break
        except OSError as exc:
            logger.warning("Could not enumerate SAPI5 voices: %s", exc)

        self._voices_cache = voices

        # Ensure selected voice is valid; default to first Female voice (never David!)
        valid_ids = {v.id for v in voices}
        if self.selected_voice_id not in valid_ids and voices:
            # Match by name if user migrated from older config
            by_name = next((v for v in voices if v.name == self.voice_name), None)
            if by_name is not None:
                self.selected_voice_id = by_name.id
            else:
                female = next((v for v in voices if v.gender == "Female"), None)
                chosen = female or voices[0]
                self.selected_voice_id = chosen.id
                self.voice_name = chosen.name
                self._save_config()
        elif self.selected_voice_id in valid_ids:
            chosen = next(v for v in voices if v.id == self.selected_voice_id)
            self.voice_name = chosen.name

        if not self.bengali_voice_id:
            bn_voice = next((v for v in voices if v.supports_bengali), None)
            if bn_voice:
                self.bengali_voice_id = bn_voice.id

        return list(voices)

    def get_voice(self, voice_id_or_name: Optional[str]) -> Optional[TTSVoiceInfo]:
        if not voice_id_or_name:
            return None
        needle = voice_id_or_name.strip()
        for v in self.list_voices():
            if v.id == needle or v.name == needle:
                return v
        return None

    def has_bengali_voice(self) -> bool:
        return any(v.supports_bengali or v.language.startswith("bn") for v in self.list_voices())

    def configure(
        self,
        *,
        voice_id: Optional[str] = None,
        voice_name: Optional[str] = None,
        bengali_voice_id: Optional[str] = None,
        speed: Optional[float] = None,
        volume: Optional[int] = None,
        enabled: Optional[bool] = None,
        language: Optional[str] = None,
        auto_language_routing: Optional[bool] = None,
    ) -> Dict[str, Any]:
        target = self.get_voice(voice_id) or self.get_voice(voice_name)
        if target is not None:
            self.selected_voice_id = target.id
            self.voice_name = target.name
        elif voice_name is not None and voice_name.strip():
            self.voice_name = voice_name.strip()

        if bengali_voice_id is not None:
            self.bengali_voice_id = bengali_voice_id.strip()

        if speed is not None:
            self.speed = max(0.5, min(float(speed), 2.0))
            self.rate = int(round((self.speed - 1.0) * 6))

        if volume is not None:
            self.volume = max(0, min(int(volume), 100))

        if enabled is not None:
            self.enabled = bool(enabled)

        if language is not None and language.strip():
            self.language = language.strip()

        if auto_language_routing is not None:
            self.auto_language_routing = bool(auto_language_routing)

        self._save_config()
        return {
            "selected_voice_id": self.selected_voice_id,
            "voice_name": self.voice_name,
            "bengali_voice_id": self.bengali_voice_id,
            "speed": self.speed,
            "rate": self.rate,
            "volume": self.volume,
            "enabled": self.enabled,
            "language": self.language,
            "auto_language_routing": self.auto_language_routing,
        }

    def is_speaking(self) -> bool:
        return self._speaking

    @staticmethod
    def _split_language_segments(text: str) -> List[Tuple[str, str]]:
        """Split mixed text into ('bn' | 'en', segment) without altering wording."""
        segments: List[Tuple[str, str]] = []
        pos = 0
        for m in _BENGALI_RUN_RE.finditer(text):
            if m.start() > pos:
                en_part = text[pos : m.start()].strip()
                if en_part:
                    segments.append(("en", en_part))
            bn_part = m.group(1).strip()
            if bn_part:
                segments.append(("bn", bn_part))
            pos = m.end()
        if pos < len(text):
            tail = text[pos:].strip()
            if tail:
                segments.append(("en", tail))
        return segments or [("en", text)]

    def _speak_piper(self, text: str, voice: TTSVoiceInfo) -> bool:
        piper_exe = self.piper_dir / "piper.exe"
        voices_dir = self.piper_dir / "espeak-ng-data" / "voices"
        if voice.id.startswith("piper:libritts:"):
            model_path = voices_dir / "en_US-libritts-high.onnx"
        else:
            model_name = voice.id.split(":", 1)[1]
            model_path = voices_dir / f"{model_name}.onnx"

        if not piper_exe.exists() or not model_path.exists():
            return False

        out_wav = self.tts_out_dir / "mehek_speech.wav"
        length_scale = round(max(0.5, min(1.8, 1.05 / max(0.5, self.speed))), 3)
        cmd = [
            str(piper_exe),
            "--model",
            str(model_path),
            "--output_file",
            str(out_wav),
            "--length_scale",
            str(length_scale),
        ]
        if voice.speaker_id is not None:
            cmd.extend(["--speaker", str(voice.speaker_id)])

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with self._lock:
            if self._stop_requested:
                return False
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(self.piper_dir),
                creationflags=creationflags,
                shell=False,
            )
            proc = self._proc

        try:
            proc.communicate(input=text.encode("utf-8"), timeout=25)
        except Exception:
            return False
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None

        if self._stop_requested or proc.returncode != 0 or not out_wav.exists():
            return False

        # Apply exact volume scaling (0..100%) to WAV PCM before playback
        if self.volume < 100:
            try:
                with wave.open(str(out_wav), "rb") as rf:
                    params = rf.getparams()
                    pcm = np.frombuffer(rf.readframes(rf.getnframes()), dtype=np.int16)
                scaled = np.clip(pcm.astype(np.float32) * (self.volume / 100.0), -32768, 32767).astype(np.int16)
                with wave.open(str(out_wav), "wb") as wf:
                    wf.setparams(params)
                    wf.writeframes(scaled.tobytes())
            except Exception:
                pass

        if self._stop_requested:
            return False

        winsound.PlaySound(str(out_wav), winsound.SND_FILENAME)
        return not self._stop_requested

    def _speak_sapi5(self, text: str, voice_name: str) -> bool:
        safe_text = text.replace("'", "''")
        voice_line = ""
        if voice_name:
            safe_voice = voice_name.replace("'", "''")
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
            if self._stop_requested:
                return False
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
            return proc.returncode == 0 and not self._stop_requested
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None

    def speak(
        self,
        text: str,
        *,
        voice_id: Optional[str] = None,
        on_start: Optional[Callable[[], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Speak text synchronously using the configured or specified offline voice."""
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return False

        self.stop()
        with self._lock:
            self._stop_requested = False
            self._speaking = True
            if on_start:
                on_start()

        try:
            primary_voice = self.get_voice(voice_id) or self.get_voice(self.selected_voice_id)
            bn_voice = self.get_voice(self.bengali_voice_id) if self.bengali_voice_id else None

            if self.auto_language_routing and voice_id is None:
                segments = self._split_language_segments(cleaned)
            else:
                segments = [("en", cleaned)]

            ok_any = False
            for lang_code, seg_text in segments:
                if self._stop_requested:
                    break
                chosen = bn_voice if (lang_code == "bn" and bn_voice is not None) else primary_voice
                if chosen is not None and chosen.engine == "piper":
                    ok = self._speak_piper(seg_text, chosen)
                else:
                    vname = chosen.name if chosen is not None else self.voice_name
                    ok = self._speak_sapi5(seg_text, vname)
                ok_any = ok_any or ok
            return ok_any
        finally:
            with self._lock:
                self._speaking = False
            if on_done:
                on_done()

    def preview_voice(
        self,
        voice_id: str,
        text: str = "Hello Somu, I am Mehek. How can I help you today?",
    ) -> bool:
        """Synthesize and play a real audio preview for a specific voice without saving it."""
        target = self.get_voice(voice_id)
        if target is None:
            return False
        return self.speak(text, voice_id=target.id)

    def stop(self) -> None:
        """Immediately terminate active speech playback."""
        with self._lock:
            self._stop_requested = True
            proc = self._proc
            self._proc = None
            self._speaking = False
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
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
            "selected_voice_id": self.selected_voice_id,
            "selected_voice": self.voice_name,
            "bengali_voice_id": self.bengali_voice_id,
            "speed": self.speed,
            "rate": self.rate,
            "volume": self.volume,
            "enabled": self.enabled,
            "language": self.language,
            "auto_language_routing": self.auto_language_routing,
            "english_available": any(v.supports_english for v in voices),
            "bengali_available": self.has_bengali_voice(),
            "bengali_note": (
                "Bengali offline TTS voice detected."
                if self.has_bengali_voice()
                else "No offline Bengali TTS voice is installed on this computer; Bengali text responses remain enabled."
            ),
        }
