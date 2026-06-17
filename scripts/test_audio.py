import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np

print("Recording...")

audio = sd.rec(
    int(5 * 44100),
    samplerate=44100,
    channels=1,
    dtype="float32",
)

sd.wait()

print("Peak:", np.max(np.abs(audio)))

write(
    "test.wav",
    44100,
    (audio * 32767).astype(np.int16),
)

print("Saved test.wav")