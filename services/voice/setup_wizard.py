# services/voice/setup_wizard.py
"""
Automated Voice Model Setup, Hardware Inspector, and Bengali TTS Evaluator.

Inspects CPU/RAM/GPU/Microphone/TTS, selects an appropriate multilingual
Faster-Whisper model (never English-only), caches/downloads it on demand,
and evaluates Bengali offline TTS feasibility without overwriting .env.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from services.automation.windows_controller import WindowsController
from services.voice.tts_manager import OfflineTTSManager

logger = logging.getLogger(__name__)


@dataclass
class HardwareProfile:
    cpu_cores: int
    total_ram_gb: float
    available_ram_gb: float
    has_gpu: bool
    gpu_name: str = ""
    gpu_vram_gb: float = 0.0
    recommended_whisper_model: str = "small"
    compute_type: str = "int8"
    device: str = "cpu"


@dataclass
class VoiceSetupReport:
    hardware: HardwareProfile
    microphone_available: bool
    microphone_devices: List[str] = field(default_factory=list)
    whisper_model: str = "small"
    whisper_cached: bool = False
    whisper_cache_path: str = ""
    tts_capabilities: Dict[str, Any] = field(default_factory=dict)
    bengali_tts_evaluation: Dict[str, Any] = field(default_factory=dict)
    status: str = "ready"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VoiceSetupWizard:
    """One-time & on-demand Voice Setup Wizard for Mehek."""

    def __init__(self, tts: Optional[OfflineTTSManager] = None) -> None:
        self.tts = tts or OfflineTTSManager()

    def detect_hardware(self) -> HardwareProfile:
        cores = os.cpu_count() or 4
        ram_info = WindowsController().get_ram_usage()
        total_ram = float(ram_info.get("total_gb", 8.0))
        avail_ram = float(ram_info.get("available_gb", 4.0))

        has_gpu = False
        gpu_name = ""
        gpu_vram = 0.0
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                shell=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = proc.stdout.strip().splitlines()[0].split(",")
                has_gpu = True
                gpu_name = parts[0].strip()
                if len(parts) > 1:
                    gpu_vram = round(float(parts[1].strip()) / 1024.0, 2)
        except Exception:
            pass

        # Select multilingual model (never English-only) based on hardware
        if has_gpu and gpu_vram >= 6.0 and total_ram >= 16.0:
            model = "medium"
            device = "cuda"
            compute = "float16"
        elif total_ram >= 12.0 and cores >= 6:
            model = "small"
            device = "cpu"
            compute = "int8"
        else:
            model = "base"
            device = "cpu"
            compute = "int8"

        return HardwareProfile(
            cpu_cores=cores,
            total_ram_gb=total_ram,
            available_ram_gb=avail_ram,
            has_gpu=has_gpu,
            gpu_name=gpu_name,
            gpu_vram_gb=gpu_vram,
            recommended_whisper_model=model,
            compute_type=compute,
            device=device,
        )

    def inspect_microphones(self) -> tuple[bool, List[str]]:
        try:
            import sounddevice as sd

            devs = [
                str(d.get("name", "Unknown"))
                for d in sd.query_devices()
                if int(d.get("max_input_channels", 0)) > 0
            ]
            return len(devs) > 0, devs
        except Exception as exc:
            logger.warning("Microphone inspection failed: %s", exc)
            return False, []

    def evaluate_bengali_tts(self, hw: HardwareProfile) -> Dict[str, Any]:
        """
        Evaluate Windows Bengali voices and AI4Bharat Indic-Speak / Indic Parler-TTS
        against the detected hardware without downloading multi-GB weights unnecessarily.
        """
        if self.tts.has_bengali_voice():
            return {
                "supported": True,
                "provider": "windows-sapi5",
                "reason": "Installed Windows Bengali voice detected.",
            }

        can_run_indic_parler = hw.has_gpu and hw.gpu_vram_gb >= 6.0 and hw.total_ram_gb >= 16.0
        return {
            "supported": False,
            "provider": "none",
            "evaluated_models": {
                "indic_parler_tts": {
                    "size_estimate_gb": 3.5,
                    "ram_required_gb": 8.0,
                    "compatible_with_this_pc": can_run_indic_parler,
                    "notes": "Requires PyTorch + ~3.5 GB weights; too heavy for CPU-only real-time desktop speech.",
                },
                "indic_speak": {
                    "size_estimate_gb": 1.2,
                    "ram_required_gb": 4.0,
                    "compatible_with_this_pc": False,
                    "notes": "Requires PyTorch/ESPnet runtime not bundled in this lightweight CPU environment.",
                },
            },
            "reason": (
                "No Windows Bengali offline voice is installed, and neural Indic TTS models "
                "(Indic Parler-TTS / Indic-Speak) require PyTorch + heavy compute. "
                "Text-based Bengali responses and Bengali STT remain supported."
            ),
        }

    def check_whisper_cache(self, model_size: str) -> tuple[bool, str]:
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        if not hf_cache.exists():
            return False, str(hf_cache)
        pattern = f"models--Systran--faster-whisper-{model_size}"
        for repo_dir in hf_cache.glob(f"{pattern}*"):
            if list(repo_dir.glob("snapshots/*/model.bin")):
                return True, str(repo_dir)
        return False, str(hf_cache)

    def inspect(self) -> VoiceSetupReport:
        hw = self.detect_hardware()
        mic_ok, mic_devs = self.inspect_microphones()
        cached, cache_path = self.check_whisper_cache(hw.recommended_whisper_model)
        return VoiceSetupReport(
            hardware=hw,
            microphone_available=mic_ok,
            microphone_devices=mic_devs,
            whisper_model=hw.recommended_whisper_model,
            whisper_cached=cached,
            whisper_cache_path=cache_path,
            tts_capabilities=self.tts.describe_capabilities(),
            bengali_tts_evaluation=self.evaluate_bengali_tts(hw),
            status="ready" if (mic_ok and cached) else "setup_recommended",
        )

    def run_setup(
        self,
        *,
        progress_cb: Optional[Callable[[str, int], None]] = None,
    ) -> VoiceSetupReport:
        """
        Execute automated first-run setup:
        1. Inspect hardware & microphone
        2. Download/cache multilingual Faster-Whisper model if missing
        3. Inspect TTS & Bengali feasibility
        """
        def _emit(msg: str, pct: int) -> None:
            if progress_cb:
                progress_cb(msg, pct)

        _emit("Inspecting CPU, RAM, GPU, and audio devices...", 15)
        hw = self.detect_hardware()
        mic_ok, mic_devs = self.inspect_microphones()

        cached, cache_path = self.check_whisper_cache(hw.recommended_whisper_model)
        if not cached:
            _emit(
                f"Downloading multilingual Faster-Whisper '{hw.recommended_whisper_model}' model...",
                45,
            )
            from faster_whisper import WhisperModel

            WhisperModel(
                hw.recommended_whisper_model,
                device=hw.device,
                compute_type=hw.compute_type,
            )
            cached, cache_path = self.check_whisper_cache(hw.recommended_whisper_model)
        else:
            _emit(
                f"Using cached Faster-Whisper '{hw.recommended_whisper_model}' model.",
                65,
            )

        _emit("Inspecting Windows offline TTS voices...", 85)
        tts_caps = self.tts.describe_capabilities()
        bn_eval = self.evaluate_bengali_tts(hw)
        _emit("Voice setup complete.", 100)

        return VoiceSetupReport(
            hardware=hw,
            microphone_available=mic_ok,
            microphone_devices=mic_devs,
            whisper_model=hw.recommended_whisper_model,
            whisper_cached=cached,
            whisper_cache_path=cache_path,
            tts_capabilities=tts_caps,
            bengali_tts_evaluation=bn_eval,
            status="ready" if mic_ok else "microphone_unavailable",
        )
