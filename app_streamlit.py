import streamlit as st
import joblib
import numpy as np
import librosa
import cv2
from fer import FER
import tempfile
import os
import sounddevice as sd
from scipy.io.wavfile import write

st.set_page_config(page_title="AI Mental Health & Emotion Detection", layout="centered")

st.title("🧠 AI Mental Health & Emotion Detection")
st.markdown("""
Detect emotions from **text**, **voice**, and **facial expressions** using AI.  
*(Demo — not for clinical use.)*
""")

tabs = st.tabs(["📝 Text", "🎤 Voice", "😊 Face"])

# ---------------- TEXT TAB ----------------
with tabs[0]:
    st.subheader("📝 Text Emotion Detection")
    model_path = "models/best_classical_model.joblib"
    vec_path = "data/processed/tfidf_vectorizer.pkl"

    if os.path.exists(model_path) and os.path.exists(vec_path):
        model = joblib.load(model_path)
        vectorizer = joblib.load(vec_path)
        text = st.text_area("Enter your text here:")
        if st.button("Predict Text Emotion"):
            if text.strip():
                X = vectorizer.transform([text])
                pred = model.predict(X)[0]
                probs = model.predict_proba(X)[0]

                # Highlighted emotion output
                emotion = "Distressed 😞" if pred == 0 else "Not Distressed 🙂"
                color = "red" if pred == 0 else "green"
                st.markdown(
                    f"<h2 style='text-align:center; color:{color};'>Predicted Emotion: {emotion}</h2>",
                    unsafe_allow_html=True
                )

                st.write("**Class Probabilities:**")
                st.bar_chart(probs)
            else:
                st.warning("Please enter some text.")
    else:
        st.error("Text model or vectorizer not found. Please train first.")

# ---------------- VOICE TAB ----------------
with tabs[1]:
    st.subheader("🎤 Voice Emotion Detection (Your Trained Model)")

    voice_model_path = "models/voice_emotion_model_ravdess.pkl"

    if not os.path.exists(voice_model_path):
        st.error("Train your voice model first (run `train_voice_model_ravdess.py`).")
    else:
        model = joblib.load(voice_model_path)
        duration = st.slider("Recording duration (seconds):", 2, 10, 4)
        if st.button("🎙 Record & Predict"):
            fs = 22050
            st.info("Recording... Speak now!")
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
            sd.wait()
            st.success("Recording complete!")

            # Save temp WAV
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                write(tmp.name, fs, (recording * 32767).astype(np.int16))
                tmp_path = tmp.name

            # Extract MFCC
            y, sr = librosa.load(tmp_path, sr=None)
            mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20), axis=1).reshape(1, -1)

            # Predict
            pred = model.predict(mfcc)[0]
            probs = model.predict_proba(mfcc)[0]

            # Highlighted voice emotion output
            st.markdown(
                f"<h2 style='text-align:center; color:#0078ff;'>🎤 Predicted Voice Emotion: {pred.capitalize()}</h2>",
                unsafe_allow_html=True
            )

            st.write("**Class Probabilities:**")
            st.bar_chart(dict(zip(model.classes_, probs)))

# ---------------- FACE TAB ----------------
with tabs[2]:
    st.subheader("😊 Face Emotion Detection")
    uploaded_file = st.file_uploader("Upload an image (face visible)", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        img = np.frombuffer(uploaded_file.read(), np.uint8)
        img = cv2.imdecode(img, cv2.IMREAD_COLOR)
        detector = FER(mtcnn=True)
        result = detector.detect_emotions(img)
        if result:
            emotion, score = detector.top_emotion(img)

            # Highlighted face emotion output
            st.markdown(
                f"<h2 style='text-align:center; color:#ff9800;'>Detected Emotion: {emotion.capitalize()} ({score:.2f})</h2>",
                unsafe_allow_html=True
            )

            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"Detected Emotion: {emotion} ({score:.2f})")
        else:
            st.warning("No face detected. Try another image.")
