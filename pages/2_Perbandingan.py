from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASSES, FIGURES_DIR, METRICS_DIR  # noqa: E402
from src.ui import footer, hero, inject_css, sidebar_nav, section_header  # noqa: E402

st.set_page_config(page_title="Perbandingan | DFT vs DWT", page_icon="📊", layout="wide")
inject_css()
sidebar_nav()
hero(
    "Perbandingan DFT vs DWT",
    "Lihat performa, confusion matrix, F1 per kelas, feature importance, dan uji McNemar.",
    ["Test set", "Confusion matrix", "Feature importance", "McNemar"],
)


@st.cache_data(show_spinner=False)
def load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_csv(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


metrics = load_json(str(METRICS_DIR / "metrics.json"))
if not metrics:
    st.error("Metrics belum tersedia. Jalankan `scripts/train_models.py`.")
    st.stop()

models = metrics["models"]
dataset = metrics["dataset"]
mcnemar = metrics.get("mcnemar_dft_vs_dwt", {})
best_name = max(models, key=lambda k: models[k]["macro_f1"])
best = models[best_name]

# Summary cards
cols = st.columns(4)
for col, name, label in zip(cols[:3], ["dft", "dwt", "fusion"], ["DFT / FFT", "DWT", "Fusion"]):
    with col:
        m = models[name]
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="label">{label}</div>
              <div class="value">{m['accuracy'] * 100:.1f}%</div>
              <div class="note">Macro F1 {m['macro_f1']:.3f} · {m['n_features']} fitur</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
with cols[3]:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="label">Model terbaik</div>
          <div class="value">{best_name.upper()}</div>
          <div class="note">Macro F1 {best['macro_f1']:.3f} · McNemar p={mcnemar.get('p_value', 0):.3g}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)

section_header("Tabel metrik", "Semua angka dihitung pada test set yang sama (speaker-disjoint).", "Hasil")
table_rows = []
for name in ["dft", "dwt", "fusion"]:
    m = models[name]
    table_rows.append(
        {
            "Model": name.upper(),
            "Accuracy": m["accuracy"],
            "Macro F1": m["macro_f1"],
            "Weighted F1": m["weighted_f1"],
            "Macro Precision": m["macro_precision"],
            "Macro Recall": m["macro_recall"],
            "Val Accuracy": m["val_accuracy"],
            "Fitur": m["n_features"],
            "Latency (ms/klip)": m["latency_ms_per_clip"],
            "Train (s)": m["train_time_s"],
        }
    )
table = pd.DataFrame(table_rows)
st.dataframe(
    table.style.format(
        {
            "Accuracy": "{:.4f}",
            "Macro F1": "{:.4f}",
            "Weighted F1": "{:.4f}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
            "Val Accuracy": "{:.4f}",
            "Latency (ms/klip)": "{:.3f}",
            "Train (s)": "{:.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
c1, c2 = st.columns([1, 1])
with c1:
    section_header("Confusion matrix", "Baris = label aktual, kolom = prediksi.", "Detail")
    selected = st.radio("Pilih model", ["dft", "dwt", "fusion"], horizontal=True, format_func=str.upper)
    img = FIGURES_DIR / f"confusion_{selected}.png"
    if img.exists():
        st.image(str(img), use_container_width=True)
with c2:
    section_header("F1 per kelas", "Kelas mana yang paling sering tertukar?", "Detail")
    rows = []
    for name in ["dft", "dwt", "fusion"]:
        report = models[name]["classification_report"]
        for label in CLASSES:
            if label in report:
                rows.append({"Model": name.upper(), "Kelas": label, "F1": report[label]["f1-score"]})
    df_f1 = pd.DataFrame(rows)
    fig = px.line(
        df_f1,
        x="Kelas",
        y="F1",
        color="Model",
        markers=True,
        color_discrete_sequence=["#1f4e79", "#2a9d8f", "#e9b44c"],
    )
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10), yaxis_range=[0, 1.05], legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
section_header("Feature importance", "Fitur mana yang paling berkontribusi pada Random Forest?", "Interpretasi")
imp_cols = st.columns(2)
for col, name in zip(imp_cols, ["dft", "dwt"]):
    with col:
        img = FIGURES_DIR / f"importance_{name}.png"
        if img.exists():
            st.image(str(img), caption=f"Top fitur — {name.upper()}", use_container_width=True)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
section_header("Uji McNemar", "Apakah perbedaan DFT dan DWT signifikan secara statistik?", "Validasi")
mc1, mc2, mc3 = st.columns(3)
mc1.metric("DFT benar, DWT salah", mcnemar.get("b", 0))
mc2.metric("DWT benar, DFT salah", mcnemar.get("c", 0))
mc3.metric("p-value", f"{mcnemar.get('p_value', 0):.4g}")
if mcnemar.get("p_value", 1) < 0.05:
    st.markdown(
        f'<div class="result-pill">Perbedaan signifikan pada α = 0,05 (χ² = {mcnemar.get("statistic", 0):.3f}).</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="warn-pill">Tidak cukup bukti perbedaan signifikan pada α = 0,05 (χ² = {mcnemar.get("statistic", 0):.3f}).</div>',
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
section_header("Kesimpulan", "Interpretasi singkat untuk laporan dan presentasi.", "Diskusi")
st.markdown(
    f"""
    - **{best_name.upper()}** memberi performa terbaik pada test set dengan accuracy
      **{best['accuracy'] * 100:.2f}%** dan macro F1 **{best['macro_f1']:.3f}**.
    - DFT/FFT unggul dalam menangkap pola frekuensi global kata pendek; DWT lebih ringkas
      ({models['dwt']['n_features']} fitur) dan tetap kompetitif, tetapi kehilangan sebagian
      detail frekuensi halus.
    - Fusion tidak selalu lebih baik karena fitur yang lebih besar dapat menambah redundansi
      dan variansi model.
    - Hasil ini adalah prototipe akademik dengan subset 10 kata; bukan sistem pengenalan
      wicara umum.
    """
)

footer()
