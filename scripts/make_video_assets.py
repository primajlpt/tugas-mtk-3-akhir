#!/usr/bin/env python
"""Generate figures used by the presentation video."""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import load_audio, preprocess_waveform  # noqa: E402
from src.config import CLASSES, DATA_PROCESSED, DEMO_DIR, SAMPLE_RATE  # noqa: E402
from src.features_dft import dft_analysis  # noqa: E402
from src.features_dwt import dwt_analysis  # noqa: E402

OUT = ROOT / "assets" / "video"
OUT.mkdir(parents=True, exist_ok=True)

TEAL = "#0f8b8d"
NAVY = "#0b1f33"
AMBER = "#e9b44c"
GREY = "#5b6b7c"

plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 11,
        "axes.edgecolor": "#c9d6e2",
        "axes.labelcolor": "#33475b",
        "xtick.color": "#5b6b7c",
        "ytick.color": "#5b6b7c",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
    }
)


def load_demo() -> tuple[np.ndarray, np.ndarray]:
    path = DEMO_DIR / "yes.wav"
    y, sr = load_audio(path, sr=SAMPLE_RATE)
    return y, preprocess_waveform(y, sr=sr)


def dataset_figure() -> None:
    manifest = pd.read_csv(DATA_PROCESSED / "manifest.csv")
    counts = manifest.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bottom = np.zeros(len(CLASSES))
    colors = {"train": "#0f6b6d", "validation": "#2a9d8f", "test": "#e9b44c"}
    labels = {"train": "Train", "validation": "Validation", "test": "Test"}
    for split in ["train", "validation", "test"]:
        values = counts.loc[split].values if split in counts.index else np.zeros(len(CLASSES))
        ax.bar(CLASSES, values, bottom=bottom, color=colors[split], label=labels[split], width=0.68)
        bottom += values
    ax.set_ylabel("Jumlah klip")
    ax.set_title("Distribusi klip per kelas dan split")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5edf4", linewidth=0.8)
    ax.set_axisbelow(True)
    for i, total in enumerate(bottom):
        ax.text(i, total + 120, f"{int(total):,}", ha="center", va="bottom", fontsize=8, color=NAVY)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_distribution.png", dpi=220, facecolor="white")
    plt.close(fig)


def preprocessing_figure() -> None:
    y_raw, _ = load_audio(DEMO_DIR / "yes.wav", sr=SAMPLE_RATE)
    y = preprocess_waveform(y_raw, sr=SAMPLE_RATE)
    t_raw = np.arange(len(y_raw)) / SAMPLE_RATE
    t = np.arange(len(y)) / SAMPLE_RATE

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), gridspec_kw={"height_ratios": [1, 1, 1.5]})
    axes[0].plot(t_raw, y_raw, color="#8aa6bd", linewidth=0.8)
    axes[0].set_title("Sebelum: waveform mentah")
    axes[0].set_xlabel("Waktu (s)")
    axes[0].set_xlim(0, max(t_raw[-1], 1.0))
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(t, y, color=TEAL, linewidth=0.9)
    axes[1].set_title("Sesudah: 1 detik, mono 16 kHz, ternormalisasi")
    axes[1].set_xlabel("Waktu (s)")
    axes[1].set_xlim(0, 1.0)
    axes[1].spines[["top", "right"]].set_visible(False)

    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=512, hop_length=160, n_mels=64)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(
        log_mel, sr=SAMPLE_RATE, hop_length=160, x_axis="time", y_axis="mel", ax=axes[2], cmap="magma"
    )
    axes[2].set_title("Spektrogram mel setelah preprocessing")
    fig.colorbar(img, ax=axes[2], format="%+2.0f dB", pad=0.01)
    fig.tight_layout()
    fig.savefig(OUT / "preprocessing.png", dpi=220, facecolor="white")
    plt.close(fig)


def dft_figure() -> None:
    _, y = load_demo()
    analysis = dft_analysis(y)
    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.6], width_ratios=[2.2, 1])

    ax0 = fig.add_subplot(gs[0, :])
    t = np.arange(len(y)) / SAMPLE_RATE
    ax0.plot(t, y, color=TEAL, linewidth=0.9)
    ax0.set_xlim(0, 1.0)
    ax0.set_title("Sinyal kata “yes” setelah preprocessing")
    ax0.set_xlabel("Waktu (s)")
    ax0.spines[["top", "right"]].set_visible(False)

    ax1 = fig.add_subplot(gs[1, 0])
    img = librosa.display.specshow(
        analysis.log_mel,
        sr=SAMPLE_RATE,
        hop_length=160,
        x_axis="time",
        y_axis="mel",
        ax=ax1,
        cmap="viridis",
    )
    ax1.set_title("Log-mel band energy (40 pita)")
    fig.colorbar(img, ax=ax1, format="%+2.0f", pad=0.01)

    ax2 = fig.add_subplot(gs[1, 1])
    mean_spectrum = analysis.magnitude.mean(axis=1)
    freqs = analysis.frequencies
    mask = freqs <= 4000
    ax2.plot(freqs[mask] / 1000, mean_spectrum[mask], color=AMBER, linewidth=1.4)
    ax2.fill_between(freqs[mask] / 1000, mean_spectrum[mask], color=AMBER, alpha=0.2)
    ax2.set_title("Spektrum DFT rata-rata")
    ax2.set_xlabel("Frekuensi (kHz)")
    ax2.set_ylabel("Magnitudo")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "dft_panel.png", dpi=220, facecolor="white")
    plt.close(fig)


def dwt_figure() -> None:
    _, y = load_demo()
    analysis = dwt_analysis(y)
    fig, axes = plt.subplots(len(analysis.coefficients), 1, figsize=(10, 6.6), sharex=True)
    colors = [NAVY] + [TEAL] * (len(analysis.coefficients) - 1)
    for ax, coeff, label, color in zip(axes, analysis.coefficients, analysis.labels, colors):
        x = np.linspace(0, 1, len(coeff))
        ax.plot(x, coeff, color=color, linewidth=0.8)
        ax.set_ylabel(label, rotation=0, labelpad=18, fontsize=9, va="center")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#eef3f8", linewidth=0.6)
    axes[0].set_title("Koefisien DWT db4 level 6 — aproksimasi dan detail")
    axes[-1].set_xlabel("Posisi ternormalisasi")
    fig.tight_layout()
    fig.savefig(OUT / "dwt_panel.png", dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    dataset_figure()
    preprocessing_figure()
    dft_figure()
    dwt_figure()
    print(f"[video-assets] -> {OUT}")


if __name__ == "__main__":
    main()
