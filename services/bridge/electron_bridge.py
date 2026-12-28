# services/bridge/electron_bridge.py
"""
Structured JSON Lines IPC Bridge between Electron (Node/React) and Python Mehek.

All structured events are written to stdout as single-line JSON objects.
All Python logging is routed to stderr so stdout remains strictly parseable.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import wave
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Preserve immutable original stdout exclusively for JSON Lines IPC; redirect
# any accidental print() calls to stderr so stdout is never corrupted.
_RAW_STDOUT = sys.__stdout__ or sys.stdout
sys.stdout = sys.stderr


def _resolve_log_dir() -> Path:
    candidates: List[Path] = []
    custom = os.getenv("MEHEK_LOG_DIR", "").strip()
    if custom:
        candidates.append(Path(custom))
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        candidates.append(Path(appdata) / "Mehek" / "logs")
    candidates.append(Path("data/logs"))

    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    return Path(".")


_LOG_DIR = _resolve_log_dir()
_BRIDGE_LOG = _LOG_DIR / "python-bridge.log"
_ERROR_LOG = _LOG_DIR / "application-errors.log"

_REDACT_RE = re.compile(r"(?i)(AIza[0-9A-Za-z_-]{20,}|(api[_-]?key|password|token|secret)\s*[:=]\s*\S+)")


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        return _REDACT_RE.sub("[REDACTED]", msg)


_root_logger = logging.getLogger()
_root_logger.setLevel(logging.INFO)
_fmt = _RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

_stderr_handler = logging.StreamHandler(sys.stderr)
_stderr_handler.setFormatter(_fmt)
_root_logger.handlers.clear()
_root_logger.addHandler(_stderr_handler)
try:
    _file_handler = logging.FileHandler(_BRIDGE_LOG, encoding="utf-8")
    _file_handler.setFormatter(_fmt)
    _err_handler = logging.FileHandler(_ERROR_LOG, encoding="utf-8")
    _err_handler.setLevel(logging.ERROR)
    _err_handler.setFormatter(_fmt)
    _root_logger.addHandler(_file_handler)
    _root_logger.addHandler(_err_handler)
except OSError:
    pass

logger = logging.getLogger("mehek.bridge")


from core.orchestrator import Mehek
from services.voice.setup_wizard import VoiceSetupWizard
from services.voice.speech_to_text import SpeechToText
from services.voice.tts_manager import OfflineTTSManager


class ElectronBridge:
    """Non-blocking JSON Lines event bridge for Mehek Desktop."""

    SAMPLE_RATE = 16000
    CHANNELS = 1
    SILENCE_RMS_THRESHOLD = 0.012
    SILENCE_TIMEOUT_SECONDS = 1.3
    MAX_UTTERANCE_SECONDS = 15.0

    def __init__(
        self,
        *,
        orchestrator: Optional[Mehek] = None,
        tts: Optional[OfflineTTSManager] = None,
        wizard: Optional[VoiceSetupWizard] = None,
        emit_fn: Optional[Any] = None,
    ) -> None:
        self._stdout_lock = threading.Lock()
        self._emit_fn = emit_fn

        self.tts = tts or OfflineTTSManager()
        self.wizard = wizard or VoiceSetupWizard(self.tts)
        self.mehek = orchestrator or Mehek(
            voice_enabled=False,
            on_provider_status=self._emit_provider_status,
        )

        self._stt: Optional[SpeechToText] = None
        self._stt_lock = threading.Lock()

        self.voice_state: str = "idle"
        self.voice_style: str = "continuous"  # "continuous" | "ptt"
        self.language: str = "en"
        self.muted: bool = False
        self.tts_enabled: bool = True

        self._voice_thread: Optional[threading.Thread] = None
        self._active_workers: List[threading.Thread] = []
        self._stop_voice_event = threading.Event()
        self._ptt_stop_event = threading.Event()
        self._last_transcript: str = ""
        self._last_transcript_time: float = 0.0
        self._confirm_lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Event Emission                                                     #
    # ------------------------------------------------------------------ #

    def emit(self, event: Dict[str, Any]) -> None:
        if self._emit_fn is not None:
            self._emit_fn(event)
            return
        line = json.dumps(event, ensure_ascii=False)
        with self._stdout_lock:
            _RAW_STDOUT.write(line + "\n")
            _RAW_STDOUT.flush()

    def _set_voice_state(self, state: str, *, detail: str = "") -> None:
        self.voice_state = state
        payload: Dict[str, Any] = {"type": "voice_state", "state": state}
        if detail:
            payload["detail"] = detail
        self.emit(payload)

    def _emit_provider_status(self, provider: str, state: str, message: str) -> None:
        self.emit(
            {
                "type": "provider_status",
                "provider": provider,
                "state": state,
                "message": message,
            }
        )

    # ------------------------------------------------------------------ #
    # Command Dispatch                                                   #
    # ------------------------------------------------------------------ #

    def handle_command(self, cmd: Dict[str, Any]) -> None:
        kind = str(cmd.get("type", "")).strip().lower()

        if kind == "ping":
            self.emit({"type": "pong", "voice_state": self.voice_state})

        elif kind == "get_state":
            self.emit(
                {
                    "type": "bridge_state",
                    "voice_state": self.voice_state,
                    "voice_style": self.voice_style,
                    "language": self.language,
                    "muted": self.muted,
                    "tts_enabled": self.tts_enabled,
                    "tts": self.tts.describe_capabilities(),
                    "has_pending_action": self.mehek._pending_action is not None,
                    "user_label": self.mehek._user_label(),
                    "settings_snapshot": self._build_settings_snapshot(),
                }
            )

        elif kind == "set_operating_mode":
            mode = str(cmd.get("mode", "")).strip().lower()
            try:
                new_mode = self.mehek.provider_manager.mode_manager.set_mode(mode)
                self.emit(
                    {
                        "type": "operating_mode_updated",
                        "mode": new_mode,
                        "settings_snapshot": self._build_settings_snapshot(),
                    }
                )
            except ValueError as exc:
                self.emit({"type": "error", "message": str(exc)})

        elif kind == "delete_memory":
            key = str(cmd.get("key", "")).strip()
            if key:
                self.mehek.memory_controller.delete_memory(key)
            self.emit(
                {
                    "type": "bridge_state",
                    "voice_state": self.voice_state,
                    "voice_style": self.voice_style,
                    "language": self.language,
                    "muted": self.muted,
                    "tts_enabled": self.tts_enabled,
                    "tts": self.tts.describe_capabilities(),
                    "has_pending_action": self.mehek._pending_action is not None,
                    "user_label": self.mehek._user_label(),
                    "settings_snapshot": self._build_settings_snapshot(),
                }
            )

        elif kind == "settings_update":
            if "user_label" in cmd:
                new_name = str(cmd["user_label"] or "").strip()
                if new_name:
                    self.mehek.capture.set_preference("user_name", new_name)
            if "default_profile" in cmd:
                prof = str(cmd["default_profile"] or "").strip()
                self.mehek.session_selected_profile = prof or None
            self.emit(
                {
                    "type": "bridge_state",
                    "voice_state": self.voice_state,
                    "voice_style": self.voice_style,
                    "language": self.language,
                    "muted": self.muted,
                    "tts_enabled": self.tts_enabled,
                    "tts": self.tts.describe_capabilities(),
                    "has_pending_action": self.mehek._pending_action is not None,
                    "user_label": self.mehek._user_label(),
                    "settings_snapshot": self._build_settings_snapshot(),
                }
            )

        elif kind == "set_operating_mode":
            mode = str(cmd.get("mode", "")).strip().lower()
            try:
                new_mode = self.mehek.provider_manager.mode_manager.set_mode(mode)
                self.emit(
                    {
                        "type": "operating_mode_updated",
                        "mode": new_mode,
                        "settings_snapshot": self._build_settings_snapshot(),
                    }
                )
            except ValueError as exc:
                self.emit({"type": "error", "message": str(exc)})

        elif kind in {"command", "text_command"}:
            req_id = str(cmd.get("id", "")).strip() or None
            text = str(cmd.get("text", "")).strip()
            speak_reply = bool(cmd.get("speak", False))
            if text:
                logger.info("Received %s (id=%s)", kind, req_id or "none")
                t = threading.Thread(
                    target=self._run_text_turn,
                    args=(text, speak_reply, req_id),
                    daemon=False,
                )
                self._active_workers = [w for w in self._active_workers if w.is_alive()]
                self._active_workers.append(t)
                t.start()

        elif kind == "voice_start":
            self.voice_style = "continuous"
            self.start_voice_session()

        elif kind == "voice_stop":
            self.stop_voice_session()

        elif kind == "voice_ptt_start":
            self.voice_style = "ptt"
            self.start_ptt()

        elif kind == "voice_ptt_stop":
            self._ptt_stop_event.set()

        elif kind == "voice_mute":
            self.muted = bool(cmd.get("muted", not self.muted))
            self.emit({"type": "mic_status", "muted": self.muted})

        elif kind == "tts_stop":
            self.tts.stop()
            self.emit({"type": "speech_status", "state": "stopped"})
            if self.voice_state == "speaking":
                self._set_voice_state("idle")

        elif kind == "tts_config":
            if "enabled" in cmd:
                self.tts_enabled = bool(cmd["enabled"])
            if "language" in cmd and cmd["language"]:
                self.language = str(cmd["language"]).strip().lower() or "en"
            cfg = self.tts.configure(
                voice_id=cmd.get("voice_id"),
                voice_name=cmd.get("voice_name"),
                bengali_voice_id=cmd.get("bengali_voice_id"),
                speed=cmd.get("speed"),
                volume=cmd.get("volume"),
                enabled=self.tts_enabled,
                language=self.language,
                auto_language_routing=cmd.get("auto_language_routing"),
            )
            self.emit({"type": "tts_config_updated", **cfg, "tts": self.tts.describe_capabilities()})

        elif kind == "tts_preview":
            voice_id = str(cmd.get("voice_id") or "").strip()
            sample = str(cmd.get("text") or "Hello Somu, I am Mehek. How can I help you today?")

            def _run_preview() -> None:
                self._set_voice_state("speaking", detail="Previewing voice...")
                self.emit({"type": "speech_status", "state": "speaking"})
                try:
                    self.tts.preview_voice(voice_id, sample)
                finally:
                    self._set_voice_state("idle")

            threading.Thread(target=_run_preview, daemon=True).start()

        elif kind == "tts_test":
            sample = str(cmd.get("text", "Hello Somu, I am Mehek. How can I help you today?"))
            threading.Thread(
                target=self._speak_text,
                args=(sample,),
                kwargs={"return_to_listening": False},
                daemon=True,
            ).start()

        elif kind == "language_set":
            self.language = str(cmd.get("language", "en")).strip().lower() or "en"
            self.emit(
                {
                    "type": "language_updated",
                    "language": self.language,
                    "support": SpeechToText.get_language_support_info(self.language),
                }
            )

        elif kind == "setup_inspect":
            report = self.wizard.inspect().to_dict()
            self.emit({"type": "setup_report", "report": report})

        elif kind == "setup_run":
            threading.Thread(target=self._run_setup_wizard, daemon=True).start()

        else:
            self.emit({"type": "error", "message": f"Unknown bridge command: {kind}"})

    # ------------------------------------------------------------------ #
    # Text Mode Execution                                                #
    # ------------------------------------------------------------------ #

    def _build_settings_snapshot(self) -> Dict[str, Any]:
        """Return a sanitized, non-secret snapshot for the modular Settings Centre."""
        from configs.settings import settings
        from services.automation.app_discovery import get_app_discovery
        from services.automation.chrome_profiles import ChromeProfileManager

        try:
            profiles = [
                {
                    "display_name": p.display_name,
                    "directory": p.directory,
                    "alias": p.alias or "",
                }
                for p in ChromeProfileManager().list_profiles()
            ]
        except Exception:
            profiles = []

        try:
            apps_count = len(get_app_discovery().catalog.list_apps())
        except Exception:
            apps_count = 0

        try:
            kpis = self.mehek.analytics.compute_kpis()
        except Exception:
            kpis = {}

        try:
            budget_summary = self.mehek.budget.summary()
        except Exception:
            budget_summary = {}

        try:
            groq_pool = self.mehek.provider_manager.model_manager.get_pool_status()
        except Exception:
            groq_pool = {}

        try:
            mode_status = self.mehek.provider_manager.mode_manager.get_mode_status()
        except Exception:
            mode_status = {"mode": "adaptive", "allowed_providers": [], "blocked_providers": [], "execution_priority": []}

        try:
            fb = self.mehek.provider_manager.fallback
            ollama_status = fb.inspect_status() if fb is not None and hasattr(fb, "inspect_status") else {
                "ollama_installed": False,
                "service_running": False,
                "installed_models": [],
                "selected_model": "",
                "qwen_available": False,
            }
        except Exception:
            ollama_status = {
                "ollama_installed": False,
                "service_running": False,
                "installed_models": [],
                "selected_model": "",
                "qwen_available": False,
            }

        return {
            "ai_providers": {
                "operating_mode": mode_status,
                "ollama": ollama_status,
                "priority": ["Oblique AI", "Groq", "Gemini"],
                "oblique": {
                    "active": True,
                    "discovered_apps": apps_count,
                },
                "groq": {
                    "enabled": bool(settings.groq_enabled),
                    "available": bool(self.mehek.groq.is_available()),
                    "model": settings.groq_model,
                    "free_tier_only": bool(settings.groq_free_tier_only),
                    "usage": budget_summary.get("groq", {}),
                },
                "groq_pool": groq_pool,
                "gemini": {
                    "enabled": True,
                    "available": bool(settings.gemini_api_key),
                    "model": settings.gemini_model,
                    "usage": budget_summary.get("gemini", {}),
                },
            },
            "browser": {
                "profiles": profiles,
                "default_profile": self.mehek.session_selected_profile or "",
            },
            "automation": {
                "destructive_confirmation": True,
                "arbitrary_shell_blocked": True,
                "discovered_apps": apps_count,
                "workflows": list(self.mehek.personalization.get_workflows().keys()),
            },
            "memory": {
                "kpis": kpis,
                "workflows_count": len(self.mehek.personalization.get_workflows()),
                "saved_profile": self.mehek.memory_controller.inspect_memories().get("profile", {}),
                "superseded_count": len(self.mehek.memory_controller.inspect_memories().get("superseded", [])),
            },
            "privacy": {
                "raw_transcripts_stored": False,
                "audio_retained": False,
                "credentials_protected": True,
            },
            "stt": SpeechToText.get_language_support_info(self.language),
        }

    def _run_text_turn(self, text: str, speak_reply: bool, req_id: Optional[str] = None) -> None:
        status_evt: Dict[str, Any] = {"type": "execution_status", "status": "running", "source": "text"}
        if req_id:
            status_evt["id"] = req_id
        self.emit(status_evt)
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                reply = self.mehek.think(
                    text,
                    speak=False,
                    confirm_callback=lambda action, args: False,
                )
            resp_evt: Dict[str, Any] = {
                "type": "assistant_response",
                "text": reply,
                "mode": "text",
                "has_pending_action": self.mehek._pending_action is not None,
            }
            if req_id:
                resp_evt["id"] = req_id
            self.emit(resp_evt)
            done_evt: Dict[str, Any] = {"type": "execution_status", "status": "completed", "source": "text"}
            if req_id:
                done_evt["id"] = req_id
            self.emit(done_evt)
            logger.info("Completed command (id=%s)", req_id or "none")
            if speak_reply and self.tts_enabled and reply:
                self._speak_text(reply, return_to_listening=False)
        except Exception as exc:
            logger.exception("Text turn failed (id=%s)", req_id or "none")
            err_evt: Dict[str, Any] = {"type": "error", "message": str(exc)}
            if req_id:
                err_evt["id"] = req_id
            self.emit(err_evt)
            fail_evt: Dict[str, Any] = {"type": "execution_status", "status": "failed", "source": "text"}
            if req_id:
                fail_evt["id"] = req_id
            self.emit(fail_evt)

    # ------------------------------------------------------------------ #
    # Voice Session & State Machine                                      #
    # ------------------------------------------------------------------ #

    def _get_stt(self) -> SpeechToText:
        with self._stt_lock:
            if self._stt is None:
                hw = self.wizard.detect_hardware()
                self._stt = SpeechToText(
                    model_size=hw.recommended_whisper_model,
                    device=hw.device,
                    compute_type=hw.compute_type,
                )
            return self._stt

    def start_voice_session(self) -> None:
        if self._voice_thread and self._voice_thread.is_alive():
            return
        mic_ok, _ = self.wizard.inspect_microphones()
        if not mic_ok:
            self._set_voice_state(
                "microphone_unavailable",
                detail="No microphone input device was detected on this system.",
            )
            return
        self._stop_voice_event.clear()
        self._voice_thread = threading.Thread(target=self._continuous_loop, daemon=True)
        self._voice_thread.start()

    def stop_voice_session(self) -> None:
        self._stop_voice_event.set()
        self._ptt_stop_event.set()
        self.tts.stop()
        self._set_voice_state("idle")

    def start_ptt(self) -> None:
        if self._voice_thread and self._voice_thread.is_alive():
            return
        mic_ok, _ = self.wizard.inspect_microphones()
        if not mic_ok:
            self._set_voice_state(
                "microphone_unavailable",
                detail="No microphone input device was detected on this system.",
            )
            return
        self._stop_voice_event.clear()
        self._ptt_stop_event.clear()
        self._voice_thread = threading.Thread(target=self._ptt_once, daemon=True)
        self._voice_thread.start()

    def _continuous_loop(self) -> None:
        while not self._stop_voice_event.is_set():
            if self.muted:
                self._set_voice_state("idle", detail="Microphone muted")
                time.sleep(0.25)
                continue

            audio = self._capture_utterance(ptt=False)
            if self._stop_voice_event.is_set():
                break
            if audio is None or len(audio) < int(self.SAMPLE_RATE * 0.35):
                continue

            self._process_audio_utterance(audio, return_to_listening=True)

        self._set_voice_state("idle")

    def _ptt_once(self) -> None:
        audio = self._capture_utterance(ptt=True)
        if audio is not None and len(audio) >= int(self.SAMPLE_RATE * 0.25) and not self._stop_voice_event.is_set():
            self._process_audio_utterance(audio, return_to_listening=False)
        else:
            self._set_voice_state("idle")

    def _capture_utterance(self, *, ptt: bool) -> Optional[np.ndarray]:
        import sounddevice as sd

        self._set_voice_state("listening")
        frames: List[np.ndarray] = []
        speech_started = False
        silence_start: Optional[float] = None
        capture_start = time.monotonic()

        try:
            with sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=self.CHANNELS,
                dtype="float32",
                blocksize=1024,
            ) as stream:
                while not self._stop_voice_event.is_set():
                    if ptt and self._ptt_stop_event.is_set():
                        break
                    if self.muted:
                        time.sleep(0.1)
                        continue
                    data, _ = stream.read(1024)
                    chunk = data[:, 0].copy()
                    rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0
                    level = min(1.0, rms * 10.0)
                    self.emit({"type": "audio_level", "level": round(level, 3)})

                    if ptt:
                        frames.append(chunk)
                    else:
                        if rms >= self.SILENCE_RMS_THRESHOLD:
                            speech_started = True
                            silence_start = None
                            frames.append(chunk)
                        elif speech_started:
                            frames.append(chunk)
                            if silence_start is None:
                                silence_start = time.monotonic()
                            elif (time.monotonic() - silence_start) >= self.SILENCE_TIMEOUT_SECONDS:
                                break

                    if (time.monotonic() - capture_start) >= self.MAX_UTTERANCE_SECONDS:
                        break
        except Exception as exc:
            logger.warning("Microphone capture error: %s", exc)
            self._set_voice_state("microphone_unavailable", detail=str(exc))
            return None

        if not frames:
            return None
        return np.concatenate(frames)

    def _process_audio_utterance(self, audio: np.ndarray, *, return_to_listening: bool) -> None:
        self._set_voice_state("processing", detail="Transcribing speech...")
        self.emit({"type": "execution_status", "status": "transcribing", "source": "voice"})

        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = Path(tf.name)
            pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(self.CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(self.SAMPLE_RATE)
                wf.writeframes(pcm16.tobytes())

            stt = self._get_stt()
            lang_arg = None if self.language == "auto" else self.language
            transcript = stt.transcribe(tmp_path, language=lang_arg).strip()
        except Exception as exc:
            logger.exception("Transcription error")
            self._set_voice_state("error", detail=f"Transcription failed: {exc}")
            return
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        if not transcript:
            self._set_voice_state("listening" if return_to_listening else "idle")
            return

        # Duplicate transcript prevention (within 2.5 seconds)
        now = time.monotonic()
        if (
            transcript.lower() == self._last_transcript.lower()
            and (now - self._last_transcript_time) < 2.5
        ):
            self._set_voice_state("listening" if return_to_listening else "idle")
            return
        self._last_transcript = transcript
        self._last_transcript_time = now

        self.emit({"type": "transcription", "text": transcript, "language": self.language})
        self.emit({"type": "execution_status", "status": "running", "source": "voice"})

        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                reply = self.mehek.think(
                    transcript,
                    speak=False,
                    confirm_callback=lambda action, args: False,
                )
            self.emit(
                {
                    "type": "assistant_response",
                    "text": reply,
                    "mode": "voice",
                    "has_pending_action": self.mehek._pending_action is not None,
                }
            )
            self.emit({"type": "execution_status", "status": "completed", "source": "voice"})
        except Exception as exc:
            logger.exception("Orchestrator failed during voice turn")
            self._set_voice_state("error", detail=str(exc))
            return

        if self.tts_enabled and reply and not self._stop_voice_event.is_set():
            self._speak_text(reply, return_to_listening=return_to_listening)
        else:
            self._set_voice_state("listening" if return_to_listening else "idle")

    def _speak_text(self, text: str, *, return_to_listening: bool) -> None:
        self._set_voice_state("speaking")
        self.emit({"type": "speech_status", "state": "speaking"})
        try:
            self.tts.speak(text)
        finally:
            self.emit({"type": "speech_status", "state": "idle"})
            if self._stop_voice_event.is_set():
                self._set_voice_state("idle")
            else:
                self._set_voice_state("listening" if return_to_listening else "idle")

    def _run_setup_wizard(self) -> None:
        try:
            report = self.wizard.run_setup(
                progress_cb=lambda msg, pct: self.emit(
                    {"type": "setup_progress", "message": msg, "percent": pct}
                )
            )
            self.emit({"type": "setup_report", "report": report.to_dict()})
        except Exception as exc:
            self.emit({"type": "error", "message": f"Voice setup failed: {exc}"})

    # ------------------------------------------------------------------ #
    # Main Loop                                                          #
    # ------------------------------------------------------------------ #

    def run_stdio_loop(self) -> None:
        logger.info("Python bridge ready (pid=%s)", os.getpid())
        self.emit({"type": "ready", "voice_state": self.voice_state, "pid": os.getpid()})
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
                if isinstance(cmd, dict):
                    self.handle_command(cmd)
            except json.JSONDecodeError as exc:
                self.emit({"type": "error", "message": f"Invalid JSON command: {exc}"})
        for w in self._active_workers:
            w.join(timeout=15.0)


def main() -> None:
    bridge = ElectronBridge()
    bridge.run_stdio_loop()


if __name__ == "__main__":
    main()
