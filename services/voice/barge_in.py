from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd


@dataclass
class BargeInConfig:
    sample_rate: int = 16000
    channels: int = 1
    block_size: int = 1024

    voice_threshold: float = 0.018
    trigger_seconds: float = 0.45
    cooldown_seconds: float = 0.15
    max_watch_seconds: float = 120.0


class BargeInMonitor:
    """
    Lightweight voice-activity based interrupt watcher.
    """

    def __init__(
        self,
        on_interrupt: Callable[[], None],
        config: BargeInConfig | None = None,
    ) -> None:
        self.on_interrupt = on_interrupt
        self.config = config or BargeInConfig()

        self._stop_event = threading.Event()
        self._triggered_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_above_threshold = 0.0
        self._last_below_threshold = time.monotonic()
        self._started_at = 0.0

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return

        self._stop_event.clear()
        self._triggered_event.clear()
        self._last_above_threshold = 0.0
        self._last_below_threshold = time.monotonic()
        self._started_at = time.monotonic()

        self._worker = threading.Thread(target=self._run, daemon=True, name="BargeInMonitor")
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()

    def triggered(self) -> bool:
        return self._triggered_event.is_set()

    def _run(self) -> None:
        sample_rate = self.config.sample_rate
        block_size = self.config.block_size
        channels = self.config.channels

        def callback(indata, frame_count, time_info, status):
            if status:
                return

            rms = float(np.sqrt(np.mean(np.square(indata))))
            now = time.monotonic()

            with self._lock:
                if rms >= self.config.voice_threshold:
                    self._last_above_threshold = now
                    self._last_below_threshold = 0.0
                else:
                    self._last_below_threshold = now

        try:
            with sd.InputStream(
                samplerate=sample_rate,
                channels=channels,
                blocksize=block_size,
                callback=callback,
            ):
                while not self._stop_event.is_set():
                    now = time.monotonic()

                    if now - self._started_at > self.config.max_watch_seconds:
                        break

                    with self._lock:
                        above = self._last_above_threshold
                        below = self._last_below_threshold

                    if above > 0 and (now - above) >= self.config.trigger_seconds:
                        if (below == 0.0) or (now - below <= self.config.cooldown_seconds):
                            self._triggered_event.set()
                            try:
                                self.on_interrupt()
                            except Exception:
                                pass
                            break

                    time.sleep(0.03)
        except Exception:
            # Fail closed: do not interrupt if audio monitoring cannot start.
            return
        finally:
            self._worker = None
