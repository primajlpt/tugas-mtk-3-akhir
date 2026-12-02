from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS,
    CLASSES,
    DATA_PROCESSED,
    FIGURES_DIR,
    METRICS_DIR,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
)
from src.ui import (  # noqa: E402
    footer,
    hero,
    info_card,
    inject_css,
    metric_card,
    pipeline,
    section_header,
    sidebar_nav,
)

st.set_page_config(
    page_title="DFT vs DWT | Pengenalan Kata Pendek",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


@st.cache_data(show_spinner=False)
def load_json(path: str, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_manifest() -> pd.DataFrame:
    path = DATA_PROCESSED / "manifest.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


metrics = load_json(str(METRICS_DIR / "metrics.json"), default={})
manifest = load_manifest()
feature_meta = load_json(str(DATA_PROCESSED / "feature_meta.json"), default={})

sidebar_nav()

hero()

if not metrics:
    st.warning(
        "Artefak model belum ditemukan. Jalankan `scripts/prepare_data.py`, "
        "`scripts/extract_features.py`, dan `scripts/train_models.py` terlebih dahulu."
    )
    st.stop()

models = metrics.get("models", {})
dft = models.get("dft", {})
dwt = models.get("dwt", {})
fusion = models.get("fusion", {})
dataset = metrics.get("dataset", {})
best_name = max(models, key=lambda k: models[k].get("macro_f1", 0)) if models else "dft"
best = models.get(best_name, {})
mcnemar = metrics.get("mcnemar_dft_vs_dwt", {})

cols = st.columns(4)
with cols[0]:
    metric_card("Akurasi DFT", f"{dft.get('accuracy', 0) * 100:.1f}%", f"Macro F1 {dft.get('macro_f1', 0):.3f}")
with cols[1]:
    metric_card("Akurasi DWT", f"{dwt.get('accuracy', 0) * 100:.1f}%", f"Macro F1 {dwt.get('macro_f1', 0):.3f}")
with cols[2]:
    metric_card("Akurasi Fusion", f"{fusion.get('accuracy', 0) * 100:.1f}%", f"Macro F1 {fusion.get('macro_f1', 0):.3f}")
with cols[3]:
    metric_card("Total Klip", f"{dataset.get('n_train', 0) + dataset.get('n_validation', 0) + dataset.get('n_test', 0):,}", "10 kata · split speaker-aware")

st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)

left, right = st.columns([1.35, 1])
with left:
    section_header("Apa yang dibandingkan?", "Dua representasi sinyal yang berbeda, satu klasifier yang sama.", "Ringkasan")
    st.markdown(
        f"""
        Proyek ini membandingkan **DFT/FFT** dan **DWT** sebagai ekstraktor fitur untuk
        mengenali 10 kata pendek dari dataset **Speech Commands**. Kedua cabang memakai
        preprocessing, split train/validation/test, dan **Random Forest** yang sama agar
        perbandingannya adil.

        - **DFT/FFT** menangkap pola frekuensi global melalui spektrum dan log-mel band energy.
        - **DWT** menangkap pola multiresolusi melalui energi subband dan dinamika temporal.
        - **Fusion** menggabungkan keduanya sebagai pembanding tambahan.
        """
    )
    pipeline()

    st.markdown(
        f"""
        <div class="glass-card" style="margin-top:0.2rem;">
          <h4>Temuan utama</h4>
          <p>
            Model terbaik pada test set adalah <b>{best_name.upper()}</b> dengan
            akurasi <b>{best.get('accuracy', 0) * 100:.2f}%</b> dan macro F1
            <b>{best.get('macro_f1', 0):.3f}</b>. Uji McNemar DFT vs DWT menghasilkan
            p = <b>{mcnemar.get('p_value', 0):.4g}</b>, sehingga perbedaan performa
            kedua representasi dapat dievaluasi secara statistik.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    section_header("Konfigurasi eksperimen", "Ringkasan data dan model.", "Setup")
    info_card("Dataset", f"Speech Commands v0.02 · {len(CLASSES)} kata · {dataset.get('n_train', 0):,} train / {dataset.get('n_validation', 0):,} validasi / {dataset.get('n_test', 0):,} test")
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    info_card("Fitur", f"DFT/FFT: {dataset.get('n_features_dft', 0)} fitur · DWT: {dataset.get('n_features_dwt', 0)} fitur · Fusion: {dataset.get('n_features_dft', 0) + dataset.get('n_features_dwt', 0)} fitur")
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    rf = metrics.get("models", {}).get("dft", {}).get("params", {})
    info_card(
        "Model",
        f"Random Forest {rf.get('n_estimators', 100)} pohon · max_depth {rf.get('max_depth', 16)} · "
        "class_weight balanced_subsample · split resmi per speaker",
    )
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    info_card("Evaluasi", "Accuracy, macro F1, precision, recall, confusion matrix, McNemar, latency inferensi")

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
section_header("Jelajahi dashboard", "Semua fitur utama ada di halaman terpisah.", "Navigasi")

nav_cols = st.columns(4)
nav_items = [
    ("🎙️", "Prediksi", "Upload WAV atau pilih contoh, lihat waveform, spektrogram, DFT, DWT, dan top-3 prediksi.", "pages/1_Prediksi.py"),
    ("📊", "Perbandingan", "Confusion matrix, F1 per kelas, feature importance, dan uji McNemar.", "pages/2_Perbandingan.py"),
    ("🧪", "Eksperimen", "Distribusi data, parameter, kurva n_estimators, dan contoh preprocessing.", "pages/3_Eksperimen.py"),
    ("🧮", "Metodologi", "Rumus DFT, DWT, Random Forest, dan batasan penelitian.", "pages/5_Metodologi.py"),
]
for col, (icon, title, desc, page) in zip(nav_cols, nav_items):
    with col:
        st.markdown(
            f'<div class="glass-card"><h4>{icon} {title}</h4><p>{desc}</p></div>',
            unsafe_allow_html=True,
        )
        st.page_link(page, label=f"Buka {title}", icon="🔗")

with st.expander("Lihat distribusi kelas dan ringkasan dataset"):
    if not manifest.empty:
        counts = (
            manifest.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
        )
        st.dataframe(counts, use_container_width=True)
        st.caption(
            f"Total {len(manifest):,} klip · {manifest['speaker'].nunique():,} speaker unik · "
            "split mengikuti validation_list.txt dan testing_list.txt resmi."
        )
    else:
        st.info("Manifest belum tersedia.")

footer()
