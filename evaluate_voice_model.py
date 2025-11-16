import joblib
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load model
model = joblib.load("models/voice_emotion_model_ravdess.pkl")

# Load your training data again (for testing demo)
import numpy as np
import librosa, os

DATA_DIR = "data/ravdess/Audio_Speech_Actors_01-24"
emotion_map = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}
X, y = [], []
for root, _, files in os.walk(DATA_DIR):
    for f in files:
        if f.endswith(".wav"):
            emotion_id = f.split("-")[2]
            emotion = emotion_map.get(emotion_id)
            if emotion:
                path = os.path.join(root, f)
                y_, sr = librosa.load(path, sr=None)
                mfcc = np.mean(librosa.feature.mfcc(y=y_, sr=sr, n_mfcc=20), axis=1)
                X.append(mfcc)
                y.append(emotion)
X, y = np.array(X), np.array(y)

# Predictions
preds = model.predict(X)

print("\nClassification Report:")
print(classification_report(y, preds))

# Confusion Matrix
cm = confusion_matrix(y, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(y), yticklabels=np.unique(y))
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix — RAVDESS Voice Emotion Model")
plt.show()
