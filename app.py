"""Streamlit app: klasifikasi suara lingkungan ESC-50 (CNN Log-Mel & SVM)."""
import json
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

# ---------- Konfigurasi (harus sama dengan notebook) ----------
SR = 22050
DUR = 5
TARGET_LEN = SR * DUR
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
N_MFCC = 40

MODEL_DIR = Path(__file__).parent / "model"

st.set_page_config(page_title="ESC-50 Audio Classifier", page_icon="🔊", layout="wide")


# ---------- Arsitektur CNN (harus identik dengan export_model_cell.py) ----------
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


# ---------- Load artefak (di-cache) ----------
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    with open(MODEL_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    cnn = AudioCNN(num_classes=50)
    cnn.load_state_dict(torch.load(MODEL_DIR / "cnn.pt", map_location="cpu"))
    cnn.eval()

    svm_path = MODEL_DIR / "svm.joblib"
    svm = joblib.load(svm_path) if svm_path.exists() else None
    return meta, cnn, svm


# ---------- Preprocessing (identik dengan notebook) ----------
def load_audio(file) -> np.ndarray:
    y, _ = librosa.load(file, sr=SR, mono=True)
    return y.astype(np.float32)


def fix_audio_length(y, target_len=TARGET_LEN):
    y = np.asarray(y, dtype=np.float32)
    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    return y


def extract_features_both(y, sr=SR):
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)

    tab = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        centroid.mean(axis=1), centroid.std(axis=1),
        rolloff.mean(axis=1), rolloff.std(axis=1),
        rms.mean(axis=1), rms.std(axis=1),
    ]).astype(np.float32)
    return tab, log_mel


def predict_cnn(cnn, log_mel, mean, std):
    x = (log_mel[np.newaxis, np.newaxis, :, :] - mean) / (std + 1e-6)
    with torch.no_grad():
        logits = cnn(torch.from_numpy(x.astype(np.float32)))
        return torch.softmax(logits, dim=1).numpy()[0]


# ---------- UI ----------
st.title("🔊 Klasifikasi Suara Lingkungan (ESC-50)")
st.caption("Unggah klip audio, lalu model akan memprediksi salah satu dari 50 kelas suara.")

if not (MODEL_DIR / "cnn.pt").exists() or not (MODEL_DIR / "meta.json").exists():
    st.error(
        "File model belum ada di folder `model/`. Jalankan sel export di notebook "
        "(lihat `export_model_cell.py`) lalu salin `cnn.pt`, `meta.json`, dan "
        "`svm.joblib` ke folder `model/`."
    )
    st.stop()

meta, cnn, svm = load_artifacts()
idx_to_cat = {int(k): v for k, v in meta["idx_to_cat"].items()}
major_map = meta["major_map"]

with st.sidebar:
    st.header("Pengaturan")
    options = ["CNN (Log-Mel)"] + (["SVM RBF (Tabular)"] if svm is not None else [])
    model_choice = st.radio("Model", options)
    st.markdown(
        f"- Sample rate: `{SR} Hz`\n- Durasi input: `{DUR} detik`\n- Jumlah kelas: `50`"
    )

uploaded = st.file_uploader("Upload audio", type=["wav", "mp3", "ogg", "flac"])

if uploaded is None:
    st.info("Belum ada file. Upload klip audio (idealnya ±5 detik).")
    st.stop()

y_full = load_audio(uploaded)
total_sec = len(y_full) / SR

start = 0.0
if total_sec > DUR:
    st.warning(f"Audio berdurasi {total_sec:.1f} detik. Model memakai jendela {DUR} detik.")
    start = st.slider("Mulai dari detik ke-", 0.0, float(total_sec - DUR), 0.0, 0.1)

y = fix_audio_length(y_full[int(start * SR):])
st.audio(y, sample_rate=SR)

tab_feats, log_mel = extract_features_both(y)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Hasil Prediksi")
    if model_choice.startswith("CNN"):
        probs = predict_cnn(cnn, log_mel, meta["mel_mean"], meta["mel_std"])
        top_idx = np.argsort(probs)[::-1][:5]
        best = int(top_idx[0])
        cat = idx_to_cat[best]
        st.metric("Prediksi", cat.replace("_", " ").title(), f"{probs[best] * 100:.1f}% confidence")
        st.write(f"Kelompok: **{major_map[cat]}**")

        top_df = pd.DataFrame({
            "Kelas": [idx_to_cat[int(i)].replace("_", " ") for i in top_idx],
            "Probabilitas": [float(probs[i]) for i in top_idx],
        }).set_index("Kelas")
        st.bar_chart(top_df)
    else:
        pred = int(svm.predict(tab_feats.reshape(1, -1))[0])
        cat = idx_to_cat[pred]
        st.metric("Prediksi", cat.replace("_", " ").title())
        st.write(f"Kelompok: **{major_map[cat]}**")
        st.caption("SVM tidak menyediakan probabilitas pada konfigurasi notebook ini.")

with col2:
    st.subheader("Log-Mel Spectrogram")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    img = librosa.display.specshow(
        log_mel, sr=SR, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax, cmap="magma"
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
