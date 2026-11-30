# ============================================================
# Tempel sebagai sel BARU di akhir notebook (setelah semua sel dijalankan).
# Melatih model final pada SEMUA 2.000 klip lalu menyimpan artefak
# untuk app Streamlit. Hasil: folder "esc50_model/" + zip untuk diunduh.
# ============================================================
import json, joblib, shutil
os.makedirs("esc50_model", exist_ok=True)

# --- 1. CNN final (semua data, tanpa validasi) ---
mel_mean = float(X_mel.mean())
mel_std = float(X_mel.std())

full_ds = AudioMelDataset(X_mel, y_target, mel_mean, mel_std)
full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, shuffle=True)

torch.manual_seed(SEED)
final_cnn = SmallAudioCNN(num_classes=50).to(DEVICE)
opt = torch.optim.Adam(final_cnn.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=12, gamma=0.5)
crit = nn.CrossEntropyLoss()

for epoch in range(EPOCHS):
    final_cnn.train()
    for xb, yb in full_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        crit(final_cnn(xb), yb).backward()
        opt.step()
    sched.step()

torch.save(final_cnn.cpu().state_dict(), "esc50_model/cnn.pt")

# --- 2. SVM final (opsional) ---
svm_final = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", kernel="rbf", random_state=SEED))
svm_final.fit(X_tab, y_target)
joblib.dump(svm_final, "esc50_model/svm.joblib")

# --- 3. Metadata ---
idx_to_cat = df.drop_duplicates("target").set_index("target")["category"].to_dict()
meta = {
    "idx_to_cat": {str(int(k)): v for k, v in idx_to_cat.items()},
    "major_map": MAJOR_MAP,
    "mel_mean": mel_mean,
    "mel_std": mel_std,
}
with open("esc50_model/meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

shutil.make_archive("esc50_model", "zip", "esc50_model")
print("Selesai. Unduh esc50_model.zip lalu ekstrak isinya ke folder app/model/")

# Jika di Google Colab, uncomment:
# from google.colab import files; files.download("esc50_model.zip")
