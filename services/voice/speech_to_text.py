from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from faster_whisper import WhisperModel


class SpeechToText:
    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:

        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
    ) -> str:
        segments, info = self.model.transcribe(
            str(audio_path),
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 200,
            },
            **self._language_option(language),
        )

        text_parts: list[str] = []

        for segment in segments:
            text = segment.text.strip()
            if text:
                text_parts.append(text)

        final_text = " ".join(text_parts).strip()

        return final_text

    def transcribe_with_metadata(
        self,
        audio_path: str | Path,
        language: str | None = None,
    ) -> Dict[str, Any]:
        segments, info = self.model.transcribe(
            str(audio_path),
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 200,
            },
            **self._language_option(language),
        )

        results: list[Dict[str, Any]] = []

        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue

            results.append(
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": text,
                }
            )

        return {
            "language": info.language,
            "language_probability": info.language_probability,
            "segments": results,
        }

    @staticmethod
    def _language_option(language: str | None) -> Dict[str, str]:
        if language:
            return {"language": language}
        return {}

    @staticmethod
    def get_language_support_info(language_code: str = "en") -> Dict[str, Any]:
        """
        Report offline Faster-Whisper language support without silently
        falling back to cloud STT.
        """
        code = (language_code or "en").strip().lower()
        if code in {"en", "english"}:
            return {
                "language": "en",
                "offline_supported": True,
                "engine": "faster-whisper",
                "note": "English is supported offline with high accuracy.",
            }
        if code in {"bn", "bengali", "bangla"}:
            return {
                "language": "bn",
                "offline_supported": True,
                "engine": "faster-whisper",
                "note": (
                    "Bengali is supported offline via multilingual Whisper, though "
                    "the default 'base' model has lower accuracy than 'small'/'medium'."
                ),
            }
        return {
            "language": code,
            "offline_supported": False,
            "engine": "faster-whisper",
            "note": f"Offline recognition for '{code}' is not verified; cloud STT is not enabled silently.",
        }
