from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from services.voice.microphone import MicrophoneRecorder
from services.voice.speech_to_text import SpeechToText


@dataclass(frozen=True)
class WakeWordResult:
    activated: bool
    transcript: str
    matched_phrase: str | None = None
    remainder: str = ""


class WakeWordDetector:
    """
    Transcript-based wake word detector.

    Flow:
        record -> transcribe -> check wake phrase

    This is still a lightweight bridge, but it is now more tolerant of:
    - punctuation from STT
    - case differences
    - tiny prefixes before the wake phrase
    - repeated wake phrase echoes
    """

    DEFAULT_PHRASES: Sequence[str] = (
        "system on",
        "wake up",
        "hey mehek",
        "okay mehek",
        "buddy",
        "mehek",
        "mehek mehek",
        "mehek on the system",
        "on the system mehek",
        "turn on the system",
    )

    MAX_PREFIX_WORDS = 3

    def __init__(
        self,
        recorder: MicrophoneRecorder,
        stt: SpeechToText,
        phrases: Sequence[str] | None = None,
    ) -> None:
        self.recorder = recorder
        self.stt = stt
        self.phrases = tuple(
            p.lower().strip()
            for p in (phrases or self.DEFAULT_PHRASES)
            if p and p.strip()
        )

        self._compiled_patterns = [
            re.compile(rf"\b{re.escape(phrase)}\b", re.I)
            for phrase in self.phrases
        ]

    def wait_for_activation(self) -> WakeWordResult:
        print("\nWaiting for wake word...")

        while True:
            audio = self.recorder.record_until_silence(
                filename="wakeword.wav",
            )

            transcript = self.stt.transcribe(audio).strip()

            if not transcript:
                continue

            result = self._analyze_transcript(transcript)

            if result.activated:
                print(
                    f"\n[wake word detected: {result.matched_phrase!r}]",
                    flush=True,
                )
                return result

            print(
                f"\nWake word not found: {transcript!r}",
                flush=True,
            )

    def _analyze_transcript(self, transcript: str) -> WakeWordResult:
        normalized = self._normalize(transcript)

        for phrase, pattern in zip(self.phrases, self._compiled_patterns):
            match = pattern.search(normalized)
            if not match:
                continue

            prefix = normalized[: match.start()].strip()
            if prefix:
                prefix_words = prefix.split()
                if len(prefix_words) > self.MAX_PREFIX_WORDS:
                    continue

            remainder = normalized[match.end():].strip()

            # If STT repeats the phrase twice, drop the repeated phrase.
            if remainder.startswith(phrase):
                remainder = remainder[len(phrase):].strip()

            print(
                "\nWAKE DEBUG"
                f"\nTranscript : {transcript!r}"
                f"\nNormalized : {normalized!r}"
                f"\nPhrase     : {phrase!r}"
                f"\nPrefix     : {prefix!r}"
                f"\nRemainder  : {remainder!r}",
                flush=True,
            )

            return WakeWordResult(
                activated=True,
                transcript=transcript,
                matched_phrase=phrase,
                remainder=remainder,
            )

        return WakeWordResult(
            activated=False,
            transcript=transcript,
        )

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text