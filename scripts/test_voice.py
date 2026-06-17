from services.voice.microphone import MicrophoneRecorder
from services.voice.speech_to_text import SpeechToText

recorder = MicrophoneRecorder()
stt = SpeechToText()

audio = recorder.record(
    duration=10,
    filename="test.wav"
)

text = stt.transcribe(audio)

print("\nTranscription:")
print(text)