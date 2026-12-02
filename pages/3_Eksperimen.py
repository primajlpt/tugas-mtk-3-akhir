from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import load_audio, preprocess_waveform  # noqa: E402
from src.config import CLASSES, DATA_PROCESSED, FIGURES_DIR, METRICS_DIR, SAMPLE_RATE  # noqa: E402
from src.plots import (  # noqa: E402
    plot_class_distribution,
    plot_spectrogram,
    plot_waveform,
)
from src.ui import footer, hero, inject_css, sidebar_nav, section_header  # noqa: E402

st.set_page_config(page_title="Eksperimen | DFT vs DWT", page_icon="🧪", layout="wide")
inject_css()
sidebar_nav()
hero(
    "Eksperimen & Dataset",
    "Distribusi data, contoh preprocessing, parameter model, dan kurva eksperimen.",
    ["Speech Commands", "10 kelas", "Speaker-disjoint", "n_estimators"],
)


@st.cache_data(show_spinner=False)
def load_json(path: str, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


@st.cache_data(show_spinner=False)
def load_csv(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


manifest = load_csv(str(DATA_PROCESSED / "manifest.csv"))
metrics = load_json(str(METRICS_DIR / "metrics.json"), default={})
feature_meta = load_json(str(DATA_PROCESSED / "feature_meta.json"), default={})
experiments = load_csv(str(METRICS_DIR / "experiments.csv"))
quality = load_csv(str(DATA_PROCESSED / "audio_quality.csv"))

if manifest.empty:
    st.error("Manifest belum tersedia. Jalankan `scripts/prepare_data.py`.")
    st.stop()

counts = manifest.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
total = len(manifest)
speakers = manifest["speaker"].nunique()

cols = st.columns(4)
cols[0].metric("Total klip", f"{total:,}")
cols[1].metric("Speaker unik", f"{speakers:,}")
cols[2].metric("Kelas", len(CLASSES))
cols[3].metric("Split", "Train / Val / Test")

section_header("Distribusi kelas", "Setiap kelas diseimbangkan agar perbandingan tidak bias.", "Dataset")
c1, c2 = st.columns([1.4, 1])
with c1:
    fig = plot_class_distribution(counts)
    st.pyplot(fig, use_container_width=True)
with c2:
    st.dataframe(counts, use_container_width=True)
    st.caption("Split mengikuti `validation_list.txt` dan `testing_list.txt` resmi Speech Commands.")

if not quality.empty:
    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    qcols = st.columns(4)
    qcols[0].metric("Durasi rata-rata", f"{quality['duration_s'].mean():.3f} s")
    qcols[1].metric("RMS rata-rata", f"{quality['rms'].mean():.4f}")
    qcols[2].metric("Clipping rata-rata", f"{quality['clipping_ratio'].mean() * 100:.3f}%")
    qcols[3].metric("Sampling rate", "16 kHz")

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
section_header("Contoh preprocessing", "Perhatikan pemotongan silence, padding/truncate 1 detik, dan normalisasi amplitudo.", "Sinyal")
demo_label = st.selectbox("Pilih kelas contoh", CLASSES, index=0)
row = manifest[(manifest["label"] == demo_label) & (manifest["split"] == "test")].iloc[0]
y_raw, sr = load_audio(row["abs_path"], sr=SAMPLE_RATE)
y_proc = preprocess_waveform(y_raw, sr=sr)

pc1, pc2 = st.columns(2)
with pc1:
    st.pyplot(plot_waveform(y_raw, sr=sr, title=f"Sebelum — {demo_label}"), use_container_width=True)
with pc2:
    st.pyplot(plot_waveform(y_proc, sr=sr, title=f"Setelah — {demo_label}"), use_container_width=True)
st.pyplot(plot_spectrogram(y_proc, sr=sr, title=f"Spektrogram setelah preprocessing — {demo_label}"), use_container_width=True)
st.caption(f"Sumber: `{row['path']}` · speaker `{row['speaker']}`")

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
section_header("Parameter & fitur", "Konfigurasi yang dipakai pada eksperimen utama.", "Model")
if metrics:
    p1, p2, p3 = st.columns(3)
    p1.metric("Fitur DFT", feature_meta.get("dft", {}).get("n_features", 0))
    p2.metric("Fitur DWT", feature_meta.get("dwt", {}).get("n_features", 0))
    p3.metric("Pohon RF", metrics["models"]["dft"]["params"].get("n_estimators", 400))
    with st.expander("Lihat konfigurasi lengkap"):
        st.json(
            {
                "dft": feature_meta.get("dft", {}),
                "dwt": feature_meta.get("dwt", {}),
                "random_forest": metrics["models"]["dft"]["params"],
                "dataset": metrics.get("dataset", {}),
            }
        )

if not experiments.empty:
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    section_header("Kurva parameter", "Pengaruh jumlah pohon Random Forest terhadap macro F1.", "Eksperimen")
    ec1, ec2 = st.columns([1.2, 1])
    with ec1:
        img = FIGURES_DIR / "experiment_n_estimators.png"
        if img.exists():
            st.image(str(img), use_container_width=True)
    with ec2:
        st.dataframe(
            experiments.style.format({"accuracy": "{:.4f}", "macro_f1": "{:.4f}", "train_time_s": "{:.1f}"}),
            use_container_width=True,
            hide_index=True,
        )
    st.caption("DFT tetap unggul pada semua nilai n_estimators; penambahan pohon memberi perbaikan kecil tetapi waktu latih meningkat.")

footer()
