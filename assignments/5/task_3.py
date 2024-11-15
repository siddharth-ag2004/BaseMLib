import librosa
import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import os

def extract_mfcc(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)  # Load audio
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc.T

mfccs = extract_mfcc("../../data/external/voice/archive/recordings/1_jackson_1.wav")

def plot_mfcc(mfcc, title="MFCC"):
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfcc.T, x_axis='time')
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.show()

plot_mfcc(mfccs, title="MFCC for Digit 0")
