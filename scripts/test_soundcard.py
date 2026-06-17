import soundcard as sc
import numpy as np
from scipy.io.wavfile import write

mics = sc.all_microphones()

print("\nAvailable microphones:\n")

for i, mic in enumerate(mics):
    print(i, mic)

default_mic = sc.default_microphone()

print("\nUsing:", default_mic)

print("\nSpeak for 5 seconds...\n")

audio = default_mic.record(
    samplerate=48000,
    numframes=48000 * 5,
)

peak = np.max(np.abs(audio))

print("Peak:", peak)

audio = (audio * 32767).astype(np.int16)

write(
    "soundcard_test.wav",
    48000,
    audio,
)

print("Saved soundcard_test.wav")