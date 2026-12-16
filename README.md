# CBIR Makanan Indonesia – Streamlit

## Struktur repo GitHub (akhir)
```
├── app.py
├── requirements.txt
└── artifacts/            <- hasil ekstrak artifacts.zip dari Colab
    ├── ResNet50_core.weights.h5
    ├── gallery_features.npy
    ├── gallery_meta.csv
    ├── gallery_thumbs/   (5.192 thumbnail)
    ├── sample_queries/
    ├── config.json
    └── tabel3.csv
```

## Langkah
1. Colab: tempel isi `export_streamlit.py` sebagai sel baru di paling bawah notebook, jalankan, lalu unduh `artifacts.zip`.
2. Ekstrak `artifacts.zip` ke folder ini sehingga ada folder `artifacts/` di samping `app.py`.
3. (Opsional, tes lokal) `pip install -r requirements.txt` lalu `streamlit run app.py`.
4. Push ke GitHub **lewat git/GitHub Desktop** (upload lewat browser dibatasi 25 MB per file, sedangkan bobot ResNet50 ~94 MB).
5. https://share.streamlit.io → New app → pilih repo, branch, `app.py` → Deploy.
6. Video demo maks 2 menit → YouTube. Submit link Streamlit + Codeocean + YouTube sebelum 27 Des 2026.
