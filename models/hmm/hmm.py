import librosa
import numpy as np
import os
import matplotlib.pyplot as plt
import librosa.display
import hmmlearn.hmm as hmm
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings("ignore", message="n_fft=2048 is too large for input signal")


def extract_mfcc(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T


def mfcc_subplot(ax, mfcc, title, vmin, vmax):
    librosa.display.specshow(mfcc.T, x_axis='time', ax=ax, vmin=vmin, vmax=vmax, cmap='viridis')
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("MFCC Coefficients")


def visualisation():

    for name in ["george", "nicolas"]:
        # Gather all MFCCs to compute shared vmin and vmax
        all_mfccs = []
        for i in range(10):
            file_path = f"../../data/external/voice/archive/recordings/{i}_{name}_0.wav"
            all_mfccs.append(extract_mfcc(file_path))

        # Compute global vmin and vmax for color consistency
        all_mfccs_combined = np.vstack(all_mfccs)
        vmin, vmax = all_mfccs_combined.min(), all_mfccs_combined.max()

        # Plot digits 0-4
        fig, axes = plt.subplots(5, 1, figsize=(12, 10), constrained_layout=True)
        for i, ax in enumerate(axes):
            mfccs = all_mfccs[i]
            mfcc_subplot(ax, mfccs, title=f"MFCC for Digit {i}", vmin=vmin, vmax=vmax)

        fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=vmin, vmax=vmax)),
                    ax=axes, location='right', shrink=0.8)

        plt.savefig(f"../../assignments/5/figures/mfcc_1_{name}.png")
        plt.show()

        # Plot digits 5-9
        fig, axes = plt.subplots(5, 1, figsize=(12, 10), constrained_layout=True)
        for i, ax in enumerate(axes):
            mfccs = all_mfccs[i + 5]
            mfcc_subplot(ax, mfccs, title=f"MFCC for Digit {i+5}", vmin=vmin, vmax=vmax)

        fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=vmin, vmax=vmax)),
                    ax=axes, location='right', shrink=0.8)

        plt.savefig(f"../../assignments/5/figures/mfcc_2_{name}.png")
        plt.show()

def main_hmm():
    def extract_mfcc(file_path, n_mfcc=13):
        try:
            y, sr = librosa.load(file_path, sr=None) 
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            return mfcc.T
        except Exception as e:
            print(f"Warning: Could not process {file_path}. Error: {e}")
            return None

    def train_hmm_for_digit(features, n_components=5):
        model = hmm.GaussianHMM(n_components=n_components, covariance_type='diag', n_iter=1000)
        lengths = [len(f) for f in features]
        concatenated_features = np.vstack(features)  
        model.fit(concatenated_features, lengths=lengths)  
        return model

    dataset_path = "../../data/external/voice/archive/recordings"
    digit_models = {}

    num_digits = 10

    digit_features = {i: [] for i in range(num_digits)}

    for filename in os.listdir(dataset_path):
        if filename.endswith(".wav"):
            digit = int(filename.split("_")[0]) 
            file_path = os.path.join(dataset_path, filename)
            mfcc_features = extract_mfcc(file_path)
            if mfcc_features is not None:
                digit_features[digit].append(mfcc_features)

    train_features = {i: [] for i in range(num_digits)}
    test_features = {i: [] for i in range(num_digits)}

    for digit in range(num_digits):
        train_idx, test_idx = train_test_split(range(len(digit_features[digit])),test_size=0.2,random_state=42)

        train_features[digit] = [digit_features[digit][i] for i in range(len(digit_features[digit])) if i in train_idx]
        test_features[digit] = [digit_features[digit][i] for i in range(len(digit_features[digit])) if i in test_idx]

    for digit in range(num_digits):
        features = [mfcc for mfcc in train_features[digit]]
        digit_models[digit] = train_hmm_for_digit(features)

    def predict_digit(mfcc_features, models):
        X = mfcc_features 
        scores = []
        
        for digit, model in models.items():
            try:
                score = model.score(X)
                scores.append(score)
            except:
                scores.append(float('-inf')) 
        
        return np.argmax(scores)

    correct_predictions = 0
    total_predictions = 0

    for actual_digit in range(num_digits):
        for mfcc_features in test_features[actual_digit]:
            predicted_digit = predict_digit(mfcc_features, digit_models)
            if predicted_digit == actual_digit:
                correct_predictions += 1
            total_predictions += 1

    accuracy = correct_predictions / total_predictions
    print(f"Model accuracy on test set: {accuracy * 100:.2f}%")


    custom_folder_path = "../../data/external/voice/custom"


    def custom_recordings(models, folder_path):
        total_predictions = 0
        correct_predictions = 0
        for filename in os.listdir(folder_path):
            if filename.endswith(".wav"):
                file_path = os.path.join(folder_path, filename)
                mfcc_features = extract_mfcc(file_path)
                if mfcc_features is not None:
                    predicted_digit = predict_digit(mfcc_features, models)
                    print(f"File {filename} predicted as digit: {predicted_digit}")
                    total_predictions += 1
                    actual_digit = int(filename.split("_")[-1].split(".")[0])
                    if predicted_digit == actual_digit:
                        correct_predictions += 1
        accuracy = correct_predictions / total_predictions
        print(f"Model accuracy on custom recordings: {accuracy * 100:.2f}%")
    
    custom_recordings(digit_models, custom_folder_path)


# main_hmm()