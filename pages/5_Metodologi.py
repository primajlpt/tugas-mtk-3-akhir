from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DWT_LEVEL,
    DWT_WAVELET,
    FRAME_LENGTH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)
from src.ui import footer, hero, inject_css, sidebar_nav, pipeline, section_header  # noqa: E402

st.set_page_config(page_title="Metodologi | DFT vs DWT", page_icon="🧮", layout="wide")
inject_css()
sidebar_nav()
hero(
    "Metodologi & Matematika",
    "Rumus inti, alur pengolahan, dan batasan penelitian yang dipakai di dashboard.",
    ["DFT/FFT", "DWT", "Random Forest", "Evaluasi"],
)

section_header("Alur sistem", "Dari audio mentah sampai keputusan dan laporan.", "Pipeline")
pipeline()
st.caption(
    f"Sampling rate {SAMPLE_RATE} Hz · frame {FRAME_LENGTH} sampel ({FRAME_LENGTH / SAMPLE_RATE * 1000:.1f} ms) · "
    f"hop {HOP_LENGTH} sampel ({HOP_LENGTH / SAMPLE_RATE * 1000:.1f} ms) · FFT {N_FFT} titik · {N_MELS} mel band · "
    f"DWT {DWT_WAVELET} level {DWT_LEVEL}."
)

section_header("DFT / FFT", "Representasi frekuensi dari sinyal diskrit.", "Teori")
st.markdown(
    "DFT mengubah sinyal waktu diskrit $x[n]$ menjadi koefisien frekuensi $X[k]$. "
    "Implementasi FFT mempercepat perhitungan DFT dari $O(N^2)$ menjadi $O(N \\log N)$."
)
st.latex(r"X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-j 2\pi k n / N}, \qquad k = 0,1,\ldots,N-1")
st.markdown("Sebelum DFT, sinyal dibingkai dan diberi window Hann agar kebocoran spektral berkurang:")
st.latex(r"x_w[n] = x[n]\, w[n], \qquad w[n] = 0.5\left(1 - \cos\frac{2\pi n}{N-1}\right)")
st.markdown(
    "Fitur DFT/FFT yang dipakai: log-mel band energy yang di-*pooling* menjadi 16 segmen waktu, "
    "mean/std tiap band, serta spectral centroid, bandwidth, rolloff, flatness, flux, RMS, dan ZCR."
)

section_header("DWT", "Representasi multiresolusi melalui filter low-pass dan high-pass.", "Teori")
st.markdown(
    "DWT mendekomposisi sinyal menjadi aproksimasi $cA_j$ dan detail $cD_j$ pada beberapa level. "
    "Setiap level melakukan low-pass/high-pass filtering lalu downsampling by 2."
)
st.latex(r"cA_j[n] = \sum_k h[k]\, cA_{j-1}[2n-k], \qquad cD_j[n] = \sum_k g[k]\, cA_{j-1}[2n-k]")
st.markdown("Energi subband dan energi relatif dihitung sebagai:")
st.latex(r"E_j = \sum_n |c_j[n]|^2, \qquad \tilde{E}_j = \frac{E_j}{\sum_m E_m}")
st.markdown(
    f"Kami memakai wavelet `{DWT_WAVELET}` level {DWT_LEVEL}, lalu menambahkan energi relatif per 8 segmen waktu "
    "untuk menangkap dinamika temporal kata."
)

section_header("Random Forest", "Klasifier ensemble berbasis banyak decision tree.", "Teori")
st.markdown(
    "Random Forest melatih $T$ pohon pada bootstrap sample dan subset fitur acak, lalu menggabungkan "
    "prediksi melalui majority voting. Tujuannya menurunkan variansi tanpa menambah bias secara berlebihan."
)
st.latex(r"\hat{y} = \operatorname{mode}\left\{ h_t(\mathbf{x}) \right\}_{t=1}^{T}")
st.markdown(
    "Parameter utama: 400 pohon, `max_features='sqrt'`, `class_weight='balanced_subsample'`, "
    "dan `random_state=42` agar reproducible."
)

section_header("Evaluasi", "Metrik yang dipakai untuk membandingkan DFT dan DWT.", "Teori")
st.latex(r"\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}")
st.latex(r"F1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}")
st.markdown(
    "Macro F1 merata-ratakan F1 setiap kelas sehingga kelas minoritas tetap diperhitungkan. "
    "Uji McNemar membandingkan pola benar/salah dua model pada test set yang sama:"
)
st.latex(r"\chi^2 = \frac{(|b-c|-1)^2}{b+c}")
st.markdown("dengan $b$ = DFT benar & DWT salah, dan $c$ = DWT benar & DFT salah.")

section_header("Batasan", "Hal yang perlu disampaikan jujur di laporan.", "Diskusi")
st.markdown(
    """
    - Dataset dibatasi pada **10 kata pendek** dari Speech Commands, bukan pengenalan wicara umum.
    - Split menggunakan daftar resmi, tetapi subset train dibatasi 2.500 klip/kelas untuk efisiensi komputasi.
    - Hasil adalah **prototipe indikatif**, bukan sertifikasi alat atau diagnosis kerusakan fisik.
    - Audio di luar domain (musik, bahasa lain, noise berat) dapat menurunkan akurasi secara drastis.
    - Perbandingan DFT vs DWT bergantung pada desain fitur; hasil tidak otomatis berlaku untuk semua tugas audio.
    """
)

section_header("Referensi", "Sumber utama yang dipakai.", "Literatur")
st.markdown(
    """
    1. Warden, P. (2018). *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*. arXiv:1804.03209.
    2. Proakis, J. G., & Manolakis, D. G. *Digital Signal Processing: Principles, Algorithms, and Applications*.
    3. Mallat, S. (1989). *A Theory for Multiresolution Signal Decomposition: The Wavelet Representation*. IEEE TPAMI.
    4. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
    5. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR.
    6. McFee, B. et al. (2015). *librosa: Audio and Music Signal Analysis in Python*.
    """
)

footer()
