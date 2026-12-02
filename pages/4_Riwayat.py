from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import HISTORY_DIR  # noqa: E402
from src.ui import footer, hero, inject_css, sidebar_nav, section_header  # noqa: E402

st.set_page_config(page_title="Riwayat | DFT vs DWT", page_icon="🕘", layout="wide")
inject_css()
sidebar_nav()
hero(
    "Riwayat Prediksi",
    "Semua prediksi yang kamu simpan dari halaman Prediksi, lengkap dengan ekspor CSV.",
    ["Histori", "Filter model", "Ekspor"],
)

HISTORY_PATH = HISTORY_DIR / "history.csv"

if not HISTORY_PATH.exists():
    st.info("Belum ada riwayat. Buka halaman **Prediksi**, jalankan satu audio, lalu klik **Simpan ke riwayat**.")
    footer()
    st.stop()

history = pd.read_csv(HISTORY_PATH)
if history.empty:
    st.info("Riwayat masih kosong.")
    footer()
    st.stop()

section_header("Ringkasan", "Aktivitas pengujian yang tersimpan.", "Histori")
cols = st.columns(4)
cols[0].metric("Total prediksi", len(history))
cols[1].metric("Model terpakai", history["model"].nunique() if "model" in history else 0)
cols[2].metric("Rata-rata confidence", f"{history['confidence'].mean() * 100:.1f}%" if "confidence" in history else "-")
cols[3].metric("Prediksi benar (demo)", int((history["prediction"] == history["true_label"]).sum()) if "true_label" in history else "-")

section_header("Tabel riwayat", "Filter berdasarkan model atau kata prediksi.", "Data")
f1, f2 = st.columns(2)
with f1:
    model_filter = st.multiselect("Model", sorted(history["model"].dropna().unique().tolist()), default=sorted(history["model"].dropna().unique().tolist()))
with f2:
    label_filter = st.multiselect("Prediksi", sorted(history["prediction"].dropna().unique().tolist()), default=sorted(history["prediction"].dropna().unique().tolist()))

filtered = history[history["model"].isin(model_filter) & history["prediction"].isin(label_filter)]
st.dataframe(filtered, use_container_width=True, hide_index=True)

st.download_button(
    "⬇️ Unduh CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="riwayat_prediksi.csv",
    mime="text/csv",
)

with st.expander("Hapus riwayat"):
    st.warning("Tindakan ini menghapus seluruh riwayat prediksi lokal.")
    if st.button("Hapus semua riwayat"):
        HISTORY_PATH.unlink(missing_ok=True)
        st.success("Riwayat dihapus. Muat ulang halaman untuk melihat perubahan.")
        st.rerun()

footer()
