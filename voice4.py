import numpy as np
import librosa
import joblib
import sounddevice as sd

# ==============================
# Load Trained Model
# ==============================
model = joblib.load(r"C:\Users\ADMIN\Desktop\voice recognization project\voice_recognization_model.pkl")
print("📂 Model loaded successfully!")

# ==============================
# Extract Features Function
# ==============================
def extract_features(file_path, duration=5.0, n_mfcc=13):
    audio, sr = librosa.load(file_path, sr=None, duration=duration)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    features = np.mean(mfccs.T, axis=0)
    return features.reshape(1, -1)

# ==============================
# Predict from WAV File
# ==============================
def predict_from_file(file_path):
    features = extract_features(file_path)
    prediction = model.predict(features)[0]
    print(f"🎤 Test file: {file_path}")
    print(f"🗣 Predicted Speaker: {prediction}")
    return prediction

# ==============================
# Predict from Microphone (Optional)
# ==============================
def predict_from_mic(seconds=3, fs=22050):
    print("🎙 Speak now...")
    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()

    mfccs = librosa.feature.mfcc(y=audio, sr=fs, n_mfcc=13)
    features = np.mean(mfccs.T, axis=0).reshape(1, -1)

    prediction = model.predict(features)[0]
    print(f"🗣 Predicted Speaker (Mic): {prediction}")
    return prediction

# ==============================
# Example Usage
# ==============================
# 1. Predict from a WAV file
predict_from_file(r"C:\Users\ADMIN\Desktop\voice recognization project\dataset\speaker2\Tess\OAF_angry\OAF_back_angry.wav")

# 2. Predict from live microphone (uncomment to use)
predict_from_mic(3)