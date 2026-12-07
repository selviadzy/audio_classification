
import io
import json
from pathlib import Path

import joblib
import librosa
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. KONFIGURASI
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

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# 2. ARSITEKTUR MODEL SMALL AUDIO CNN
# Harus sama dengan arsitektur saat training di notebook.
# =========================================================

def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(
            c_in,
            c_out,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),

        nn.Conv2d(
            c_out,
            c_out,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),

        nn.MaxPool2d(2)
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
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# =========================================================
# 3. PREPROCESSING AUDIO
# Mengikuti preprocessing pada notebook.
# =========================================================

def fix_audio_length(y, target_len=TARGET_LEN):
    y = np.asarray(y, dtype=np.float32)

    if y.ndim > 1:
        y = np.mean(y, axis=-1)

    if len(y) > target_len:
        y = y[:target_len]

    elif len(y) < target_len:
        y = np.pad(
            y,
            (0, target_len - len(y)),
            mode="constant"
        )

    return y


# =========================================================
# 4. EKSTRAKSI FITUR
# Mengikuti extract_features_both() pada notebook.
# =========================================================

def extract_features_both(y, sr=SR):

    # Log-Mel Spectrogram
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    ).astype(np.float32)

    # MFCC
    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(mel),
        n_mfcc=N_MFCC
    )

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # RMS Energy
    rms = librosa.feature.rms(
        y=y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Menggabungkan fitur tabular
    tab_feats = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),

        centroid.mean(axis=1),
        centroid.std(axis=1),

        rolloff.mean(axis=1),
        rolloff.std(axis=1),

        rms.mean(axis=1),
        rms.std(axis=1)
    ]).astype(np.float32)

    # Bentuk input untuk kedua model
    tab_input = tab_feats.reshape(1, -1)

    mel_input = log_mel[np.newaxis, :, :]
    mel_input = mel_input[np.newaxis, :, :, :]

    return tab_input, mel_input


# =========================================================
# 5. MEMUAT MODEL DAN METADATA
# =========================================================

@st.cache_resource
def load_artifacts():

    required_files = [
        MODEL_DIR / "svm.joblib",
        MODEL_DIR / "cnn.pt",
        MODEL_DIR / "meta.json"
    ]

    missing = [
        file.name
        for file in required_files
        if not file.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "File model belum lengkap di folder esc50_model: "
            + ", ".join(missing)
        )

    # Memuat model SVM
    svm_model = joblib.load(
        MODEL_DIR / "svm.joblib"
    )

    # Memuat model CNN
    cnn_model = AudioCNN(
        num_classes=50
    ).to(DEVICE)

    state_dict = torch.load(
        MODEL_DIR / "cnn.pt",
        map_location=DEVICE,
        weights_only=True
    )

    cnn_model.load_state_dict(state_dict)
    cnn_model.eval()

    # Memuat metadata
    with open(
        MODEL_DIR / "meta.json",
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    idx_to_cat = {
        int(key): value
        for key, value in metadata["idx_to_cat"].items()
    }

    major_map = metadata.get(
        "major_map",
        {}
    )

    mel_mean = float(
        metadata["mel_mean"]
    )

    mel_std = float(
        metadata["mel_std"]
    )

    return (
        svm_model,
        cnn_model,
        idx_to_cat,
        major_map,
        mel_mean,
        mel_std
    )


# =========================================================
# 6. MENGAMBIL LIMA PREDIKSI TERATAS
# =========================================================

def get_top_predictions(
    scores,
    class_indices,
    idx_to_cat,
    top_n=5
):

    order = np.argsort(scores)[::-1][:top_n]

    rows = []

    for pos in order:

        class_idx = int(
            class_indices[pos]
        )

        category = idx_to_cat.get(
            class_idx,
            f"Kelas {class_idx}"
        )

        rows.append({
            "Kategori": category.replace(
                "_", " "
            ).title(),

            "Probabilitas": float(
                scores[pos]
            )
        })

    return rows


# =========================================================
# 7. TAMPILAN APLIKASI STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Klasifikasi Audio ESC-50",
    page_icon="🔊",
    layout="centered"
)

st.title("🔊 Klasifikasi Audio ESC-50")

st.write(
    "Unggah rekaman audio untuk memprediksi kategori "
    "suara menggunakan model SVM RBF atau SmallAudioCNN."
)

with st.expander("Format audio yang didukung"):

    st.write(
        "Unggah file WAV, MP3, FLAC, OGG, atau M4A. "
        "Audio akan diubah menjadi mono, disampling ulang "
        "ke 22.050 Hz, kemudian dipotong atau ditambahkan "
        "padding hingga berdurasi 5 detik."
    )


# Upload audio
uploaded_file = st.file_uploader(
    "Pilih file audio",
    type=[
        "wav",
        "mp3",
        "flac",
        "ogg",
        "m4a"
    ]
)


# Pilihan model
model_choice = st.radio(
    "Pilih model klasifikasi",
    [
        "SVM RBF",
        "SmallAudioCNN"
    ],
    horizontal=True
)


# =========================================================
# 8. PROSES PREDIKSI
# =========================================================

if uploaded_file is not None:

    audio_bytes = uploaded_file.getvalue()

    # Memutar audio yang diunggah
    st.audio(audio_bytes)

    if st.button(
        "Klasifikasikan Audio",
        type="primary"
    ):

        try:

            with st.spinner(
                "Memuat model dan memproses audio..."
            ):

                # Memuat model dan metadata
                (
                    svm_model,
                    cnn_model,
                    idx_to_cat,
                    major_map,
                    mel_mean,
                    mel_std
                ) = load_artifacts()

                # Membaca audio
                y, _ = librosa.load(
                    io.BytesIO(audio_bytes),
                    sr=SR,
                    mono=True
                )

                # Menyeragamkan panjang audio
                y = fix_audio_length(y)

                # Ekstraksi fitur
                tab_features, mel_features = (
                    extract_features_both(y)
                )

                # -----------------------------------------
                # PREDIKSI MENGGUNAKAN SVM RBF
                # -----------------------------------------

                if model_choice == "SVM RBF":

                    predicted_idx = int(
                        svm_model.predict(
                            tab_features
                        )[0]
                    )

                    if hasattr(
                        svm_model,
                        "predict_proba"
                    ):

                        probabilities = (
                            svm_model.predict_proba(
                                tab_features
                            )[0]
                        )

                        class_indices = (
                            svm_model.classes_
                        )

                        top_rows = get_top_predictions(
                            probabilities,
                            class_indices,
                            idx_to_cat
                        )

                    else:

                        probabilities = None
                        top_rows = None

                # -----------------------------------------
                # PREDIKSI MENGGUNAKAN SMALL AUDIO CNN
                # -----------------------------------------

                else:

                    # Normalisasi Log-Mel Spectrogram
                    normalized_mel = (
                        (mel_features - mel_mean)
                        / (mel_std + 1e-6)
                    ).astype(np.float32)

                    x_tensor = torch.from_numpy(
                        normalized_mel
                    ).to(DEVICE)

                    # Prediksi CNN
                    with torch.no_grad():

                        logits = cnn_model(
                            x_tensor
                        )

                        probabilities = (
                            F.softmax(
                                logits,
                                dim=1
                            )[0].cpu().numpy()
                        )

                    predicted_idx = int(
                        np.argmax(probabilities)
                    )

                    class_indices = np.arange(
                        len(probabilities)
                    )

                    top_rows = get_top_predictions(
                        probabilities,
                        class_indices,
                        idx_to_cat
                    )

                # -----------------------------------------
                # HASIL PREDIKSI
                # -----------------------------------------

                category = idx_to_cat.get(
                    predicted_idx,
                    f"Kelas {predicted_idx}"
                )

                major = major_map.get(
                    category,
                    "Tidak diketahui"
                )

            # Menampilkan hasil
            st.success(
                "Prediksi berhasil dilakukan."
            )

            st.subheader("Hasil Prediksi")

            st.metric(
                "Kategori suara",
                category.replace(
                    "_", " "
                ).title()
            )

            st.write(
                f"**Kelompok major:** {major}"
            )

            st.write(
                f"**Model:** {model_choice}"
            )

            # -----------------------------------------
            # LIMA PREDIKSI TERATAS
            # -----------------------------------------

            if top_rows is not None:

                st.subheader(
                    "Lima Prediksi Teratas"
                )

                st.dataframe(
                    [
                        {
                            "Kategori": row["Kategori"],
                            "Probabilitas": (
                                f'{row["Probabilitas"]:.2%}'
                            )
                        }
                        for row in top_rows
                    ],
                    use_container_width=True,
                    hide_index=True
                )

                chart_data = {
                    row["Kategori"]: row["Probabilitas"]
                    for row in top_rows
                }

                st.bar_chart(chart_data)

        except FileNotFoundError as error:

            st.error(str(error))

            st.info(
                "Pastikan folder esc50_model berisi "
                "svm.joblib, cnn.pt, dan meta.json, "
                "serta berada sejajar dengan app.py."
            )

        except Exception as error:

            st.error(
                "Terjadi kesalahan saat memproses audio: "
                f"{error}"
            )


# =========================================================
# 9. FOOTER
# =========================================================

st.divider()

st.caption(
    "Proyek klasifikasi audio menggunakan dataset ESC-50."
)
