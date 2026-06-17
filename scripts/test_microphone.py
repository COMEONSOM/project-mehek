from services.voice.microphone import MicrophoneRecorder

recorder = MicrophoneRecorder()

audio_file = recorder.record(
    duration=10,
    filename="test.wav"
)

print(audio_file)