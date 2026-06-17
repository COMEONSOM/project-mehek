from __future__ import annotations

import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import winsound


@dataclass(frozen=True)
class SynthesizedSpeech:
    text: str
    audio_path: Path
    duration_seconds: float


class PiperTTS:
    def __init__(
        self,
        piper_dir: str = "piper",
        voice_name: str = "en_US-libritts-high",
        length_scale: float = 1.15,
        output_dir: str = "data/tts",
    ) -> None:
        self.piper_dir = Path(piper_dir).resolve()
        self.piper_exe = self.piper_dir / "piper.exe"
        self.voice_model = (
            self.piper_dir
            / "espeak-ng-data"
            / "voices"
            / f"{voice_name}.onnx"
        )
        self.length_scale = length_scale
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not self.piper_exe.exists():
            raise FileNotFoundError(
                f"Piper executable not found:\n{self.piper_exe}"
            )

        if not self.voice_model.exists():
            raise FileNotFoundError(
                f"Voice model not found:\n{self.voice_model}"
            )

    def synthesize(
        self,
        text: str,
        output_file: str = "response.wav",
    ) -> SynthesizedSpeech:
        safe_text = self.prepare_for_speech(text)
        if not safe_text:
            raise ValueError("No speakable text provided to Piper.")

        output_path = self._resolve_output_path(output_file)

        creationflags = 0
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW

        subprocess.run(
            [
                str(self.piper_exe),
                "--model",
                str(self.voice_model),
                "--output_file",
                str(output_path),
                "--length_scale",
                str(self.length_scale),
            ],
            input=safe_text,
            text=True,
            check=True,
            cwd=str(self.piper_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )

        return SynthesizedSpeech(
            text=safe_text,
            audio_path=output_path,
            duration_seconds=self.get_duration(output_path),
        )

    def play(
        self,
        audio_path: str | Path,
    ) -> None:
        winsound.PlaySound(
            str(Path(audio_path).resolve()),
            winsound.SND_FILENAME,
        )

    def stop(self) -> None:
        """
        Best-effort stop for Windows audio playback.
        """
        try:
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass

    def speak(
        self,
        text: str,
        output_file: str = "response.wav",
    ) -> Path:
        speech = self.synthesize(
            text,
            output_file=output_file,
        )
        self.play(speech.audio_path)
        return speech.audio_path

    @staticmethod
    def get_duration(audio_path: str | Path) -> float:
        with wave.open(str(Path(audio_path).resolve()), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()

        if frame_rate <= 0:
            return 0.0

        return frame_count / float(frame_rate)

    def _resolve_output_path(
        self,
        output_file: str,
    ) -> Path:
        output_path = Path(output_file)

        if not output_path.is_absolute():
            output_path = self.output_dir / output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path.resolve()

    @staticmethod
    def prepare_for_speech(text: str) -> str:
        cleaned = text or ""

        replacements = {
            "😊": "",
            "😂": "",
            "😄": "",
            "🌟": "",
            "✨": "",
            "❤️": "",
            "❤": "",
            "👍": "",
            "…": ".",
            "...": ".",
            "—": "-",
        }

        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)

        cleaned = re.sub(r"`{1,3}", "", cleaned)
        cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.M)
        cleaned = re.sub(r"#+\s*", "", cleaned)

        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)

        return cleaned