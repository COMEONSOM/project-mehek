from scipy.io import wavfile
import numpy as np

sr, data = wavfile.read(
    "data/recordings/conversation.wav"
)

print("Sample Rate:", sr)
print("Shape:", data.shape)
print("Dtype:", data.dtype)

print("Min:", np.min(data))
print("Max:", np.max(data))
print("Mean:", np.mean(data))
print("Std:", np.std(data))