# ======================================================================
# SEL TAMBAHAN: letakkan di PALING BAWAH notebook (Colab), jalankan SETELAH sel 1-9
# (butuh: train_df, val_df, query_df, y_train, y_val, y_query, y_gallery,
#  gallery_paths, classes, load_images, prep_original, train_model,
#  extract_features, evaluate_retrieval). Variabel data skenario 1/2 sudah
# di-del di sel 27, jadi gambar dimuat ulang di sini.
# Lama: ~10-20 menit (GPU) karena model dilatih ulang lalu bobotnya disimpan.
# ======================================================================
APP_MODEL = "ResNet50"      # ganti "MobileNetV2" bila ingin file lebih kecil (~9 MB)

import gc, json, shutil
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

gc.collect()
ART = Path("artifacts")
shutil.rmtree(ART, ignore_errors=True)
(ART / "gallery_thumbs").mkdir(parents=True)
(ART / "sample_queries").mkdir()

# 1) Latih ulang model terbaik (Skenario 2: original + augmentasi + fine-tuning)
X_tr = load_images(train_df.path, prep_original, "latih")
X_va = load_images(val_df.path,   prep_original, "validasi")
X_q  = load_images(query_df.path, prep_original, "kueri")
clf, core, hist = train_model(APP_MODEL, X_tr, y_train, X_va, y_val, augment=True)
print("Val acc terbaik:", max(hist["val_accuracy"]))

# 2) Fitur galeri (urutan = latih lalu validasi, sama dengan gallery_paths) + cek mAP
Fg = np.concatenate([extract_features(core, X_tr), extract_features(core, X_va)])
Fg = Fg / (np.linalg.norm(Fg, axis=1, keepdims=True) + 1e-12)
Fq = extract_features(core, X_q)
Fq = Fq / (np.linalg.norm(Fq, axis=1, keepdims=True) + 1e-12)
m, _, _ = evaluate_retrieval(Fq, y_query, Fg, y_gallery)
print("Cek retrieval:", {k: round(v, 4) for k, v in m.items() if k in ("P@10", "mAP")})
assert m["mAP"] > 0.5, "mAP rendah (model gagal konvergen). Jalankan ulang sel ini."

# 3) Simpan artefak
core.save_weights(ART / f"{APP_MODEL}_core.weights.h5")
np.save(ART / "gallery_features.npy", Fg.astype(np.float16))

meta = pd.DataFrame({"idx": range(len(gallery_paths)),
                     "label_name": [classes[i] for i in y_gallery]})
meta.to_csv(ART / "gallery_meta.csv", index=False)

for i, p in enumerate(gallery_paths):          # thumbnail galeri
    with Image.open(p) as im:
        im = im.convert("RGB"); im.thumbnail((200, 200))
        im.save(ART / "gallery_thumbs" / f"{i:05d}.jpg", quality=70)

for _, r in query_df.groupby("label_name").head(1).iterrows():   # contoh kueri, 1 per kelas
    with Image.open(r.path) as im:
        im = im.convert("RGB"); im.thumbnail((400, 400))
        im.save(ART / "sample_queries" / f"{r.label_name}.jpg", quality=85)

json.dump({"model": APP_MODEL, "classes": list(classes), "dim": int(Fg.shape[1])},
          open(ART / "config.json", "w"), indent=2)
try:   # tabel hasil untuk tab "Tentang"
    tabel3.to_csv(ART / "tabel3.csv", index=False)
except NameError:
    pass

shutil.make_archive("artifacts", "zip", ".", "artifacts")
from google.colab import files
files.download("artifacts.zip")
