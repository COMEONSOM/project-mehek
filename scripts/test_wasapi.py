import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

DEVICE = 12

info = sd.query_devices(DEVICE)

print(info)

rate = int(info["default_samplerate"])

print("Sample Rate:", rate)

audio = sd.rec(
    int(rate * 5),
    samplerate=rate,
    channels=1,
    device=DEVICE,
    dtype="float32",
)

print("Speak now...")

sd.wait()

peak = np.max(np.abs(audio))

print("Peak:", peak)

write(
    "wasapi_test.wav",
    rate,
    (audio * 32767).astype(np.int16),
)

print("Saved wasapi_test.wav")