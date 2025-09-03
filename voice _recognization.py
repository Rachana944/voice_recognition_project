import librosa
import numpy as np
import joblib

# Load trained model
model = joblib.load(r"C:\Users\ADMIN\Desktop\voice recognization project\voice_recognization_model.pkl")

def predict_speaker(file_path):
    # Load audio (first 5 sec to avoid long waits)
    audio, sr = librosa.load(file_path, sr=None, duration=5.0)

    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    features = np.mean(mfccs.T, axis=0).reshape(1, -1)

    # Predict speaker
    prediction = model.predict(features)
    return prediction[0]

# Example usage
print("🗣 Predicted Speaker:", predict_speaker(r"C:\Users\ADMIN\Desktop\voice recognization project\dataset\speaker2"))