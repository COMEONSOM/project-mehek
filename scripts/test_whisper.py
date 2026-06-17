from services.voice.speech_to_text import SpeechToText

stt = SpeechToText()

text = stt.transcribe(
    "data/recordings/recording_20260616_095659.wav"
)

print("\nRESULT:")
print(text)