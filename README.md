# ESC-50 Audio Classifier (Streamlit)

```
esc50_app/
├── app.py
├── requirements.txt
├── export_model_cell.py   # tempel di notebook, jalankan sekali
└── model/                 # isi: cnn.pt, svm.joblib, meta.json
```

## Langkah
1. Jalankan semua sel notebook, lalu tempel & jalankan `export_model_cell.py` sebagai sel baru.
2. Unduh `esc50_model.zip`, ekstrak isinya ke folder `model/`.
3. Jalankan lokal: `pip install -r requirements.txt && streamlit run app.py`
4. Deploy: push folder ini ke GitHub (termasuk `model/`), lalu buat app di share.streamlit.io dengan main file `app.py`.
