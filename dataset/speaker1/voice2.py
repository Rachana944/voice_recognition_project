import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib
# Path to dataset (update this to your folder)
dataset_path = r"C:\Users\ADMIN\Desktop\voice recognization project\dataset\speaker1"

X = []
y = []

print("🎵 Loading dataset...")

# Loop over speaker folders
for speaker in os.listdir(dataset_path):
    speaker_path = os.path.join(dataset_path, speaker)

    if os.path.isdir(speaker_path):  # Only process folders
        for file in os.listdir(speaker_path):
            if file.endswith(".wav"):  # Only process audio files
                file_path = os.path.join(speaker_path, file)

                try:
                    # Load audio file
                    audio, sr = librosa.load(file_path, sr=None)

                    # Extract MFCC features
                    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

                    # Convert to fixed-length vector
                    features = np.mean(mfccs.T, axis=0)

                    X.append(features)
                    y.append(speaker)  # label = folder name (speaker1, speaker2)

                    print(f"✅ Loaded: {file_path}")

                except Exception as e:
                    print(f"⚠️ Could not process {file_path}: {e}")

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

print("X shape:", X.shape)
print("y shape:", y.shape)

# Check if dataset is empty
if len(X) == 0 or len(y) == 0:
    print("❌ Dataset is empty! Please check your audio files.")
    exit()

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=77
)

# Train SVM classifier
print("\n🤖 Training model...")
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

joblib.dump(model,"voice_recognization_model.pkl")
print("model is saved as")
model=joblib.load("voice_recognization_model.pkl")
print("Model loaded back from file")

# Test with one audio file (optional)
test_file = os.path.join(dataset_path, "speaker1", os.listdir(os.path.join(dataset_path, "speaker1"))[0])
audio, sr = librosa.load(test_file, sr=None)
mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
features = np.mean(mfccs.T, axis=0).reshape(1, -1)

prediction = model.predict(features)
print(f"\n🎤 Test file: {test_file}")
print(f"🗣 Predicted Speaker: {prediction[0]}")