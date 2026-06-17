from __future__ import annotations

from dataclasses import dataclass
from threading import Event, Lock, Thread

from services.voice.text_to_speech import SynthesizedSpeech


@dataclass
class PlaybackHandle:
    speech: SynthesizedSpeech
    done_event: Event
    worker: Thread | None = None
    error: Exception | None = None

    def is_done(self) -> bool:
        return self.done_event.is_set()

    def wait(self, timeout: float | None = None) -> None:
        self.done_event.wait(timeout=timeout)
        if self.error is not None:
            raise self.error


class Speaker:
    def __init__(self, tts) -> None:
        self.tts = tts
        self._lock = Lock()
        self._current_handle: PlaybackHandle | None = None

    def prepare(self, text: str) -> SynthesizedSpeech:
        return self.tts.synthesize(text)

    def play_async(self, speech: SynthesizedSpeech) -> PlaybackHandle:
        done_event = Event()
        handle = PlaybackHandle(
            speech=speech,
            done_event=done_event,
        )

        with self._lock:
            self._current_handle = handle

        def runner() -> None:
            try:
                self.tts.play(speech.audio_path)
            except Exception as exc:
                handle.error = exc
            finally:
                done_event.set()
                with self._lock:
                    if self._current_handle is handle:
                        self._current_handle = None

        worker = Thread(
            target=runner,
            daemon=True,
        )
        handle.worker = worker
        worker.start()
        return handle

    def speak(self, text: str) -> None:
        speech = self.prepare(text)
        playback = self.play_async(speech)
        playback.wait()

    def stop(self) -> None:
        """
        Best-effort cancellation hook.
        """
        stop_methods = ("stop", "interrupt", "cancel", "abort")

        for method_name in stop_methods:
            method = getattr(self.tts, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass
                break

        with self._lock:
            handle = self._current_handle
            self._current_handle = None

        if handle is not None:
            handle.done_event.set()

    def is_playing(self) -> bool:
        with self._lock:
            handle = self._current_handle
        return handle is not None and not handle.is_done()
