"""Reusable matplotlib figures for training and the Streamlit dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .config import CLASSES, SAMPLE_RATE  # noqa: E402
from .features_dft import DFTAnalysis  # noqa: E402
from .features_dwt import DWTAnalysis  # noqa: E402

PALETTE = ["#1f4e79", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#6d597a"]
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c9d3df",
        "axes.labelcolor": "#233142",
        "axes.titlecolor": "#12263a",
        "xtick.color": "#415a77",
        "ytick.color": "#415a77",
        "axes.grid": True,
        "grid.color": "#e6edf5",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _finish(fig: plt.Figure, path: Optional[Path]) -> plt.Figure:
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", facecolor="white")
    return fig


def plot_waveform(y: np.ndarray, sr: int = SAMPLE_RATE, title: str = "Waveform", path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(10, 2.6))
    t = np.arange(len(y)) / sr
    ax.plot(t, y, color=PALETTE[0], linewidth=0.9)
    ax.fill_between(t, y, color=PALETTE[0], alpha=0.12)
    ax.set_xlim(0, max(t[-1] if len(t) else 1, 0.001))
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo")
    ax.set_title(title, loc="left", fontweight="bold")
    return _finish(fig, path)


def plot_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE, title: str = "Spektrogram", path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    spec = ax.specgram(y, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Frekuensi (Hz)")
    ax.set_ylim(0, sr / 2)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.colorbar(spec[3], ax=ax, format="%+2.0f dB", pad=0.01, label="dB")
    return _finish(fig, path)


def plot_dft_spectrum(analysis: DFTAnalysis, title: str = "Spektrum DFT", path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    mean_mag = analysis.magnitude.mean(axis=1)
    ax.plot(analysis.frequencies, 20 * np.log10(mean_mag + 1e-9), color=PALETTE[1], linewidth=1.2)
    ax.fill_between(analysis.frequencies, 20 * np.log10(mean_mag + 1e-9), -120, color=PALETTE[1], alpha=0.12)
    ax.set_xlim(0, 8000)
    ax.set_ylim(-100, max(0, float(np.max(20 * np.log10(mean_mag + 1e-9))) + 10))
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("Magnitudo (dB)")
    ax.set_title(title, loc="left", fontweight="bold")
    return _finish(fig, path)


def plot_dwt_bands(analysis: DWTAnalysis, title: str = "Energi Subband DWT", path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    labels = analysis.labels
    values = analysis.relative_energies * 100
    bars = ax.bar(labels, values, color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, f"{value:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("Energi relatif (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    return _finish(fig, path)


def plot_confusion(
    cm: np.ndarray,
    classes: Iterable[str] = CLASSES,
    title: str = "Confusion Matrix",
    path: Optional[Path] = None,
    normalize: bool = False,
):
    classes = list(classes)
    matrix = cm.astype(float)
    fmt = "d"
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
        fmt = ".2f"
    else:
        matrix = matrix.astype(int)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        cbar=False,
        square=True,
        linewidths=0.6,
        linecolor="white",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
        annot_kws={"fontsize": 8},
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)
    return _finish(fig, path)


def plot_metrics_bar(metrics: Dict[str, dict], path: Optional[Path] = None):
    names = list(metrics.keys())
    labels = [name.upper() for name in names]
    acc = [metrics[name]["accuracy"] for name in names]
    f1 = [metrics[name]["macro_f1"] for name in names]
    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    b1 = ax.bar(x - width / 2, acc, width, label="Accuracy", color=PALETTE[0])
    b2 = ax.bar(x + width / 2, f1, width, label="Macro F1", color=PALETTE[1])
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center",
                fontsize=8,
            )
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Performa Model", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    return _finish(fig, path)


def plot_feature_importance(
    names: List[str],
    importances: np.ndarray,
    title: str = "Feature Importance",
    path: Optional[Path] = None,
    top_n: int = 18,
):
    order = np.argsort(importances)[::-1][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(8.8, max(3.2, 0.28 * len(order))))
    ax.barh([names[i] for i in order], importances[order], color=PALETTE[2])
    ax.set_xlabel("Importance")
    ax.set_title(title, loc="left", fontweight="bold")
    return _finish(fig, path)


def plot_per_class_f1(reports: Dict[str, pd.DataFrame], path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(CLASSES))
    width = 0.8 / max(len(reports), 1)
    for idx, (name, report) in enumerate(reports.items()):
        values = [report.loc[label, "f1-score"] for label in CLASSES]
        ax.bar(x + idx * width - 0.4 + width / 2, values, width, label=name.upper(), color=PALETTE[idx % len(PALETTE)])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=25)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score per Kelas", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=3)
    return _finish(fig, path)


def plot_class_distribution(counts: pd.DataFrame, path: Optional[Path] = None):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bottom = np.zeros(len(counts))
    colors = {"train": PALETTE[0], "validation": PALETTE[1], "test": PALETTE[2]}
    for split in ["train", "validation", "test"]:
        if split in counts.columns:
            values = counts[split].to_numpy()
            ax.bar(counts.index, values, bottom=bottom, label=split.title(), color=colors[split])
            bottom += values
    ax.set_ylabel("Jumlah klip")
    ax.set_title("Distribusi Kelas per Split", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=3)
    ax.tick_params(axis="x", rotation=20)
    return _finish(fig, path)


def plot_experiment_curve(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Optional[Path] = None,
):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for idx, (label, group) in enumerate(df.groupby(hue)):
        ax.plot(group[x], group[y], marker="o", linewidth=2, label=str(label), color=PALETTE[idx % len(PALETTE)])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(frameon=False)
    return _finish(fig, path)
