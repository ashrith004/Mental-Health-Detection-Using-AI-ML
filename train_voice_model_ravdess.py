"""
Train a real voice emotion model using the RAVDESS dataset
Requires: librosa, scikit-learn, joblib
"""

import os
import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Path to dataset
DATA_DIR = "data/ravdess/Audio_Speech_Actors_01-24"

# RAVDESS filename pattern: 03-01-05-01-02-02-12.wav
# Position 3 (index 2) = emotion ID
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

X, y = [], []

print("🔍 Loading audio files from:", DATA_DIR)
for root, _, files in os.walk(DATA_DIR):
    for f in files:
        if f.endswith(".wav"):
            try:
                emotion_id = f.split("-")[2]
                emotion = emotion_map.get(emotion_id, None)
                if emotion is None:
                    continue

                file_path = os.path.join(root, f)
                y_, sr = librosa.load(file_path, sr=None)
                mfcc = np.mean(librosa.feature.mfcc(y=y_, sr=sr, n_mfcc=20), axis=1)
                X.append(mfcc)
                y.append(emotion)
            except Exception as e:
                print(f"⚠️ Skipping {f}: {e}")

X = np.array(X)
y = np.array(y)
print(f"✅ Loaded {len(y)} samples across {len(set(y))} emotions.")

# Build model pipeline
model = Pipeline([
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(n_estimators=200, random_state=42))
])
model.fit(X, y)

# Save trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/voice_emotion_model_ravdess.pkl")
print("🎯 Model saved to models/voice_emotion_model_ravdess.pkl")
