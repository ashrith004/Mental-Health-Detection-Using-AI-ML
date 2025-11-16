import sounddevice as sd
import scipy.io.wavfile as wav
import os

emotions = ["happy", "sad", "angry", "neutral"]
sample_rate = 22050
duration = 4  # seconds

os.makedirs("data/voice_samples", exist_ok=True)

for emotion in emotions:
    print(f"\nRecording samples for emotion: {emotion}")
    os.makedirs(f"data/voice_samples/{emotion}", exist_ok=True)
    for i in range(3):  # record 3 clips per emotion
        input(f"Press Enter and speak a {emotion} sentence ({i+1}/3)...")
        audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate,
                       channels=1, dtype='float64')
        sd.wait()
        file_path = f"data/voice_samples/{emotion}/{emotion}_{i+1}.wav"
        wav.write(file_path, sample_rate, (audio * 32767).astype('int16'))
        print(f"Saved: {file_path}")
