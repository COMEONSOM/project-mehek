from __future__ import annotations

from queue import Empty, Queue
from threading import Event, Lock, Thread

from services.voice.speaker import Speaker


class SpeechQueue:
    """
    Serialize spoken sentences in a background worker.
    """

    def __init__(self, speaker_or_tts):
        if hasattr(speaker_or_tts, "prepare") and hasattr(speaker_or_tts, "play_async"):
            self.speaker = speaker_or_tts
        else:
            self.speaker = Speaker(speaker_or_tts)

        self.queue: Queue[str] = Queue()
        self.is_speaking = False

        self._stop_event = Event()
        self._lock = Lock()
        self._current_text: str | None = None

        self.worker = Thread(
            target=self._run,
            daemon=True,
            name="SpeechQueueWorker",
        )
        self.worker.start()

    def speak(self, text: str) -> None:
        text = (text or "").strip()
        if text:
            self.queue.put(text)

    def enqueue(self, text: str) -> None:
        self.speak(text)

    def wait_until_done(self) -> None:
        self.queue.join()

    def clear(self) -> None:
        while True:
            try:
                _ = self.queue.get_nowait()
            except Empty:
                break
            else:
                self.queue.task_done()

    def stop(self) -> None:
        self._stop_event.set()
        self.clear()

        self.is_speaking = False
        with self._lock:
            self._current_text = None

        if hasattr(self.speaker, "stop"):
            try:
                self.speaker.stop()
            except Exception:
                pass

    def resume(self) -> None:
        self._stop_event.clear()

    def is_busy(self) -> bool:
        return self.is_speaking or not self.queue.empty()

    def current_text(self) -> str | None:
        with self._lock:
            return self._current_text

    def _run(self) -> None:
        while True:
            text = self.queue.get()

            try:
                if self._stop_event.is_set():
                    continue

                self.is_speaking = True
                with self._lock:
                    self._current_text = text

                self.speaker.speak(text)

            finally:
                with self._lock:
                    self._current_text = None
                self.is_speaking = False
                self.queue.task_done()
