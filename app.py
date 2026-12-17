import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="CBIR Makanan Indonesia", page_icon="🍛", layout="wide")

ART = Path(__file__).parent / "artifacts" / "artifacts"
IMG_SIZE = 224
AUTHORS = [
    ("Naufal Dimas Raya", "202310370311391"),
    ("Rachel Amanda Fausta", "202310370311386"),
]


# ---------------------------------------------------------------- model & data
@st.cache_resource(show_spinner="Memuat model (pertama kali agak lama)...")
def load_model():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    cfg = json.loads((ART / "config.json").read_text())
    name = cfg["model"]
    backbones = {
        "VGG16": (keras.applications.VGG16, keras.applications.vgg16.preprocess_input),
        "ResNet50": (keras.applications.ResNet50, keras.applications.resnet50.preprocess_input),
        "MobileNetV2": (keras.applications.MobileNetV2, keras.applications.mobilenet_v2.preprocess_input),
    }
    app, pre = backbones[name]
    # Arsitektur HARUS sama dengan make_core() di notebook
    base = app(include_top=False, weights=None, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.Lambda(pre, name="preprocess")(inp)
    x = base(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    core = keras.Model(inp, x, name=f"core_{name}")
    core.load_weights(str(ART / f"{name}_core.weights.h5"))
    return core, cfg


@st.cache_data(show_spinner="Memuat galeri...")
def load_gallery():
    feats = np.load(ART / "gallery_features.npy").astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
    meta = pd.read_csv(ART / "gallery_meta.csv")
    return feats, meta


def preprocess(img: Image.Image) -> np.ndarray:
    # sama dengan prep_original() di notebook (Skenario 2)
    arr = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
    return arr[None]


def extract(core, img):
    f = core.predict(preprocess(img), verbose=0)[0]
    return f / (np.linalg.norm(f) + 1e-12)


def search(q, G, k):
    s = G @ q
    idx = np.argpartition(-s, k)[:k]
    idx = idx[np.argsort(-s[idx])]
    return idx, s[idx]


# ---------------------------------------------------------------- UI
core, cfg = load_model()
G, meta = load_gallery()

st.title("🍛 CBIR Makanan Khas Indonesia")
st.caption(
    f"Temu kembali citra berbasis konten · ekstraksi fitur **{cfg['model']}** (fine-tuning + augmentasi) "
    f"· cosine similarity · galeri {len(meta):,} citra, {len(cfg['classes'])} kelas  \n"
    f"Oleh: {' & '.join(n for n, _ in AUTHORS)}"
)

tab_cari, tab_tentang = st.tabs(["🔍 Pencarian", "📊 Tentang & hasil eksperimen"])

with tab_cari:
    with st.sidebar:
        st.header("Pengaturan")
        k = st.select_slider("Jumlah hasil (Top-K)", options=[5, 10, 20], value=10)
        sumber = st.radio("Sumber citra kueri", ["Unggah gambar", "Contoh dari dataset"])
        st.divider()
        st.markdown("**Dibuat oleh**")
        for nama, nim in AUTHORS:
            st.caption(f"{nama}  \n{nim}")

    query_img = None
    if sumber == "Unggah gambar":
        up = st.file_uploader("Unggah foto makanan (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
        if up:
            query_img = Image.open(up).convert("RGB")
    else:
        samples = sorted((ART / "sample_queries").glob("*.jpg"))
        if samples:
            pilih = st.selectbox("Pilih contoh kueri", [p.stem for p in samples])
            query_img = Image.open(ART / "sample_queries" / f"{pilih}.jpg").convert("RGB")
        else:
            st.info("Folder sample_queries kosong.")

    if query_img is None:
        st.info("Unggah foto makanan atau pilih contoh kueri untuk mulai mencari.")
    else:
        t0 = time.perf_counter()
        q = extract(core, query_img)
        idx, sims = search(q, G, k)
        ms = (time.perf_counter() - t0) * 1000

        hasil = meta.iloc[idx].reset_index(drop=True)
        vote = hasil["label_name"].value_counts()
        pred = vote.index[0]

        c1, c2 = st.columns([1, 2])
        with c1:
            st.subheader("Kueri")
            st.image(query_img, use_container_width=True)
        with c2:
            st.subheader("Ringkasan")
            m1, m2, m3 = st.columns(3)
            m1.metric("Perkiraan kelas", pred)
            m2.metric("Kesesuaian Top-K", f"{vote.iloc[0] / k:.0%}")
            m3.metric("Waktu total", f"{ms:.0f} ms")
            st.bar_chart(vote.rename("jumlah"))

        st.subheader(f"Top-{k} citra paling mirip")
        cols_n = 5
        for row_start in range(0, k, cols_n):
            cols = st.columns(cols_n)
            for j, col in enumerate(cols):
                r = row_start + j
                if r >= k:
                    break
                with col:
                    thumb = ART / "gallery_thumbs" / f"{int(hasil.loc[r, 'idx']):05d}.jpg"
                    st.image(str(thumb), use_container_width=True)
                    st.caption(f"**#{r + 1} {hasil.loc[r, 'label_name']}**  \nsimilarity {sims[r]:.3f}")

with tab_tentang:
    st.markdown(
        """
**Pipeline**
1. Citra di-resize 224×224 lalu dinormalisasi sesuai backbone.
2. Fitur diekstraksi oleh backbone CNN (hasil fine-tuning dengan augmentasi) + Global Average Pooling, lalu dinormalisasi L2.
3. Fitur kueri dibandingkan ke seluruh fitur galeri dengan **cosine similarity**; Top-K tertinggi ditampilkan.
4. Perkiraan kelas = suara terbanyak (voting) dari Top-K.

Galeri = data latih + validasi (70% + 10%). Citra kueri uji (20%) tidak masuk galeri.
"""
    )
    tabel = ART / "tabel3.csv"
    if tabel.exists():
        st.subheader("Perbandingan performa model per skenario")
        st.dataframe(pd.read_csv(tabel).round(4), use_container_width=True, hide_index=True)
    st.subheader("Kelas pada galeri")
    st.write(", ".join(cfg["classes"]))
    st.divider()
    st.subheader("Tim penyusun")
    for nama, nim in AUTHORS:
        st.write(f"**{nama}** · {nim}")
    st.caption("Informatika (Data Science), Universitas Muhammadiyah Malang")
