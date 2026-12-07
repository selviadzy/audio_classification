import io
import json
from pathlib import Path

import librosa
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib


# =========================================================
# Konfigurasi
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "esc50_model"

SR = 22050
DUR = 5
TARGET_LEN = SR * DUR
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
N_MFCC = 40
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# Arsitektur CNN
# Harus sama dengan arsitektur AudioCNN pada notebook training.
# =========================================================
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class AudioCNN(nn.Module):
    def __init__(self, num_classes=50):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# =========================================================
# Preprocessing audio dan ekstraksi fitur
# Dibuat mengikuti extract_features_both() pada notebook.
# =========================================================
def fix_audio_length(y, target_len=TARGET_LEN):
    y = np.asarray(y, dtype=np.float32)

    if y.ndim > 1:
        y = np.mean(y, axis=-1)

    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")

    return y


def extract_features_both(y, sr=SR):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel),
        n_mfcc=N_MFCC,
    )
    centroid = librosa.feature.spectral_centroid(
