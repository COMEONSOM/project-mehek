import numpy as np
import sounddevice as sd

for device_id in [1, 6, 12, 17, 23, 24]:
    try:
        print(f"\nTesting device {device_id}...")

        recording = sd.rec(
            3 * 16000,
            samplerate=16000,
            channels=1,
            dtype="int16",
            device=device_id,
        )

        sd.wait()

        peak = np.max(np.abs(recording))

        print(f"Peak = {peak}")

    except Exception as e:
        print(f"ERROR: {e}")