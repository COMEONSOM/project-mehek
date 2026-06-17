from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write


@dataclass
class MicrophoneConfig:
    sample_rate: int = 16000
    channels: int = 1
    recordings_dir: str = "data/recordings"

    silence_threshold: float = 0.015
    silence_duration: float = 4.0
    pre_roll_seconds: float = 0.5

    max_recording_seconds: int = 60
    block_size: int = 1024


class MicrophoneRecorder:
    def __init__(
        self,
        config: MicrophoneConfig | None = None,
    ) -> None:
        self.config = config or MicrophoneConfig()

        Path(self.config.recordings_dir).mkdir(
            parents=True,
            exist_ok=True,
        )

    def list_devices(self) -> None:
        print("\nAvailable Audio Devices:\n")
        print(sd.query_devices())

    def _build_filename(self, filename: str | None) -> Path:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"recording_{timestamp}.wav"

        return Path(self.config.recordings_dir) / filename

    def record(
        self,
        duration: int = 10,
        filename: str | None = None,
    ) -> Path:
        output_path = self._build_filename(filename)

        print(f"\nRecording for {duration} seconds...")
        print("Speak now...\n")

        recording = sd.rec(
            int(duration * self.config.sample_rate),
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="float32",
        )

        sd.wait()

        self._save_audio(recording, output_path)
        return output_path

    def record_until_silence(
        self,
        filename: str = "conversation.wav",
    ) -> Path:
        output_path = self._build_filename(filename)

        sample_rate = self.config.sample_rate
        block_size = self.config.block_size

        frames: list[np.ndarray] = []
        pre_roll = deque(
            maxlen=max(
                1,
                int(
                    self.config.pre_roll_seconds
                    * sample_rate
                    / block_size
                ),
            )
        )

        speech_started = False
        silence_chunks = 0
        silence_limit = max(
            1,
            int(
                self.config.silence_duration
                * sample_rate
                / block_size
            ),
        )

        start_time = time.time()

        print("\nListening...")

        def callback(
            indata,
            frame_count,
            time_info,
            status,
        ):
            nonlocal speech_started
            nonlocal silence_chunks

            if status:
                print(status)

            chunk = indata.copy()
            volume = float(np.sqrt(np.mean(np.square(chunk))))

            if not speech_started:
                pre_roll.append(chunk)

                if volume > self.config.silence_threshold:
                    speech_started = True
                    frames.extend(pre_roll)
                    pre_roll.clear()
                    silence_chunks = 0
            else:
                frames.append(chunk)

                if volume > self.config.silence_threshold:
                    silence_chunks = 0
                else:
                    silence_chunks += 1

        with sd.InputStream(
            samplerate=sample_rate,
            channels=self.config.channels,
            callback=callback,
            blocksize=block_size,
        ):
            while True:
                if speech_started and silence_chunks >= silence_limit:
                    break

                if time.time() - start_time > self.config.max_recording_seconds:
                    print("\nMax recording time reached.")
                    break

                time.sleep(0.05)

        if not frames:
            print("\nNo speech detected.")

            silent_audio = np.zeros(
                (sample_rate, self.config.channels),
                dtype=np.float32,
            )
            self._save_audio(silent_audio, output_path)
            return output_path

        audio = np.concatenate(frames, axis=0)
        self._save_audio(audio, output_path)
        return output_path

    def record_until_enter(
        self,
        filename: str | None = None,
    ) -> Path:
        output_path = self._build_filename(filename)

        print("\nListening...")
        print("Press ENTER to stop.\n")

        frames = []

        def callback(
            indata,
            frame_count,
            time_info,
            status,
        ):
            if status:
                print(status)

            frames.append(indata.copy())

        with sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            callback=callback,
        ):
            input()

        audio = np.concatenate(frames, axis=0)
        self._save_audio(audio, output_path)
        return output_path

    def _save_audio(
        self,
        audio: np.ndarray,
        output_path: Path,
    ) -> None:
        audio = np.asarray(audio, dtype=np.float32)
        audio = np.clip(audio, -1.0, 1.0)

        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        mean = float(np.mean(np.abs(audio))) if audio.size else 0.0

        # print(f"Peak Volume : {peak:.4f}")
        # print(f"Mean Volume : {mean:.4f}")

        audio_int16 = (audio * 32767).astype(np.int16)

        write(
            str(output_path),
            self.config.sample_rate,
            audio_int16,
        )


if __name__ == "__main__":
    recorder = MicrophoneRecorder()
    recorder.list_devices()
    recorder.record_until_silence()