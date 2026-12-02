from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import audio_quality, load_audio, preprocess_waveform, wav_bytes  # noqa: E402
from src.config import DEMO_DIR, HISTORY_DIR, SAMPLE_RATE  # noqa: E402
from src.features_dft import dft_analysis  # noqa: E402
from src.features_dwt import dwt_analysis  # noqa: E402
from src.inference import load_models, models_available, predict_waveform  # noqa: E402
from src.plots import plot_dft_spectrum, plot_dwt_bands, plot_spectrogram, plot_waveform  # noqa: E402
from src.ui import footer, hero, inject_css, sidebar_nav, metric_card, section_header  # noqa: E402

st.set_page_config(page_title="Prediksi | DFT vs DWT", page_icon="🎙️", layout="wide")
inject_css()
sidebar_nav()
hero(
    "Prediksi Kata Pendek",
    "Unggah satu klip WAV atau pilih contoh dari test set, lalu bandingkan prediksi DFT, DWT, dan fusion.",
    ["Upload WAV", "Top-3 prediksi", "Analisis sinyal", "Riwayat"],
)

HISTORY_PATH = HISTORY_DIR / "history.csv"


@st.cache_resource(show_spinner=False)
def get_models():
    return load_models()


@st.cache_data(show_spinner=False)
def demo_index() -> dict:
    path = DEMO_DIR / "index.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def append_history(row: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if HISTORY_PATH.exists():
        old = pd.read_csv(HISTORY_PATH)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(HISTORY_PATH, index=False)


if not models_available():
    st.error("Model belum tersedia. Jalankan `scripts/train_models.py` terlebih dahulu.")
    st.stop()

models = get_models()
demos = demo_index()

left, right = st.columns([1.25, 1])
with left:
    section_header("Masukan audio", "Format yang didukung: WAV, FLAC, OGG. Audio akan di-resample ke 16 kHz mono.", "Input")
    uploaded = st.file_uploader("Unggah file audio", type=["wav", "flac", "ogg", "mp3"], label_visibility="collapsed")

    demo_options = ["— pilih contoh test set —"] + [f"{label} · {meta['file']}" for label, meta in demos.items()]
    demo_choice = st.selectbox("Atau pilih contoh dari test set", demo_options)
    source_name = None
    true_label = None
    audio_bytes = None

    if uploaded is not None:
        source_name = uploaded.name
        audio_bytes = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            y_raw, sr = load_audio(tmp_path, sr=SAMPLE_RATE)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    elif demo_choice != demo_options[0]:
        label = demo_choice.split(" · ")[0]
        meta = demos[label]
        path = DEMO_DIR / meta["file"]
        source_name = f"demo_{label}.wav"
        true_label = label
        y_raw, sr = load_audio(path, sr=SAMPLE_RATE)
        audio_bytes = path.read_bytes()
    else:
        st.info("Pilih file atau contoh audio untuk mulai.")
        y_raw = None

    if y_raw is not None:
        y = preprocess_waveform(y_raw, sr=SAMPLE_RATE)
        st.audio(wav_bytes(y, sr=SAMPLE_RATE), format="audio/wav")
        q = audio_quality(y, sr=SAMPLE_RATE)
        qcols = st.columns(4)
        with qcols[0]:
            metric_card("Durasi", f"{q['duration_s']:.2f} s", "setelah preprocessing")
        with qcols[1]:
            metric_card("Sampling rate", f"{q['sampling_rate'] / 1000:.0f} kHz", "mono 16-bit")
        with qcols[2]:
            metric_card("RMS", f"{q['rms']:.3f}", "energi rata-rata")
        with qcols[3]:
            metric_card("Clipping", f"{q['clipping_ratio'] * 100:.2f}%", "sampel jenuh")

with right:
    section_header("Model & hasil", "Pilih model utama untuk kartu prediksi. Semua model tetap dihitung.", "Inferensi")
    model_choice = st.radio(
        "Model utama",
        options=["dft", "dwt", "fusion"],
        format_func=lambda x: {"dft": "DFT / FFT", "dwt": "DWT", "fusion": "Fusion DFT + DWT"}[x],
        horizontal=True,
    )
    st.caption("Model utama memengaruhi kartu prediksi dan grafik probabilitas. Tabel perbandingan menampilkan ketiganya.")

if y_raw is None:
    footer()
    st.stop()

with st.spinner("Mengekstrak fitur dan menjalankan model..."):
    result = predict_waveform(y, models=models, sr=SAMPLE_RATE)

chosen = result[model_choice]
top = chosen["top3"]
pred = chosen["prediction"]
conf = chosen["confidence"]

res_cols = st.columns([1.2, 1, 1])
with res_cols[0]:
    st.markdown(
        f"""
        <div class="glass-card">
          <div class="section-kicker">Prediksi {model_choice.upper()}</div>
          <div style="font-family:Sora,sans-serif;font-size:2.1rem;font-weight:800;color:#0b1f33;line-height:1.1;margin:0.2rem 0;">
            {pred.upper()}
          </div>
          <div style="color:#5b6b7c;font-size:0.9rem;">Confidence <b>{conf * 100:.1f}%</b></div>
          {f'<div class="result-pill" style="margin-top:0.55rem;">Label demo: {true_label}</div>' if true_label else '<div class="warn-pill" style="margin-top:0.55rem;">Label asli tidak diketahui</div>'}
        </div>
        """,
        unsafe_allow_html=True,
    )
with res_cols[1]:
    st.markdown(
        f"""
        <div class="glass-card">
          <div class="section-kicker">Top-2</div>
          <div style="font-size:1.05rem;font-weight:700;color:#12263a;margin-top:0.35rem;">{top[1]['label'].upper()}</div>
          <div style="color:#5b6b7c;font-size:0.86rem;">{top[1]['probability'] * 100:.1f}%</div>
          <div style="height:0.6rem"></div>
          <div style="font-size:1.05rem;font-weight:700;color:#12263a;">{top[2]['label'].upper()}</div>
          <div style="color:#5b6b7c;font-size:0.86rem;">{top[2]['probability'] * 100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with res_cols[2]:
    st.markdown(
        f"""
        <div class="glass-card">
          <div class="section-kicker">Sumber</div>
          <div style="font-size:0.92rem;font-weight:700;color:#12263a;margin-top:0.35rem;word-break:break-all;">{source_name}</div>
          <div style="color:#5b6b7c;font-size:0.82rem;margin-top:0.35rem;">10 kelas · 16 kHz · 1 detik</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📈 Probabilitas", "🌊 Analisis sinyal", "📋 Semua model"])
with tab1:
    prob_df = pd.DataFrame(
        [{"Kata": label, "Probabilitas": value} for label, value in chosen["probabilities"].items()]
    ).sort_values("Probabilitas", ascending=True)
    fig = px.bar(
        prob_df,
        x="Probabilitas",
        y="Kata",
        orientation="h",
        color="Probabilitas",
        color_continuous_scale=["#dceef5", "#0f8b8d"],
        text=prob_df["Probabilitas"].map(lambda v: f"{v * 100:.1f}%"),
    )
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, 1.05], tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_waveform(y, sr=SAMPLE_RATE, title="Waveform setelah preprocessing"), use_container_width=True)
        st.pyplot(plot_spectrogram(y, sr=SAMPLE_RATE, title="Spektrogram"), use_container_width=True)
    with c2:
        st.pyplot(plot_dft_spectrum(dft_analysis(y), title="Spektrum DFT rata-rata"), use_container_width=True)
        st.pyplot(plot_dwt_bands(dwt_analysis(y), title="Energi relatif subband DWT"), use_container_width=True)

with tab3:
    rows = []
    for name in ["dft", "dwt", "fusion"]:
        rows.append(
            {
                "Model": name.upper(),
                "Prediksi": result[name]["prediction"],
                "Confidence": f"{result[name]['confidence'] * 100:.1f}%",
                "Top-2": f"{result[name]['top3'][1]['label']} ({result[name]['top3'][1]['probability'] * 100:.1f}%)",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if true_label:
        st.caption(f"Label demo: **{true_label}**. Prediksi yang benar ditandai dengan confidence tinggi, bukan jaminan absolut.")

    save_cols = st.columns([1, 1, 2])
    with save_cols[0]:
        if st.button("💾 Simpan ke riwayat", use_container_width=True):
            append_history(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "source": source_name,
                    "true_label": true_label or "",
                    "model": model_choice,
                    "prediction": pred,
                    "confidence": round(conf, 4),
                    "top3": json.dumps(top),
                }
            )
            st.success("Tersimpan ke riwayat.")
    with save_cols[1]:
        st.download_button(
            "⬇️ Unduh hasil JSON",
            data=json.dumps(
                {
                    "source": source_name,
                    "true_label": true_label,
                    "model": model_choice,
                    "prediction": pred,
                    "confidence": conf,
                    "top3": top,
                    "all_models": result,
                },
                indent=2,
            ),
            file_name=f"prediksi_{Path(source_name).stem}.json",
            mime="application/json",
            use_container_width=True,
        )

st.info(
    "Catatan: prediksi adalah keluaran prototipe akademik. Audio di luar domain Speech Commands "
    "(musik, suara lingkungan, bahasa lain) dapat menghasilkan prediksi yang tidak bermakna."
)
footer()
