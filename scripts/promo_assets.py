#!/usr/bin/env python
"""Generate visual assets for the vertical promo video."""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qrcode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import load_audio, preprocess_waveform  # noqa: E402
from src.config import DEMO_DIR, SAMPLE_RATE  # noqa: E402
from src.features_dft import dft_analysis  # noqa: E402
from src.features_dwt import dwt_analysis  # noqa: E402

OUT = ROOT / "assets" / "promo"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#08111d"
TEAL = "#2dd4bf"
AMBER = "#f5b544"
WHITE = "#f4f8fb"
MUTED = "#8fa6bb"
APP_URL = "https://primajlpt-tugas-mtk-3-akhir.streamlit.app"


def _fig(w: float, h: float) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    return fig, ax


def _save(fig: plt.Figure, name: str) -> None:
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(OUT / name, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"[asset] {name}")


def spectrogram(word: str, name: str, color: str = "magma") -> None:
    y, sr = load_audio(DEMO_DIR / f"{word}.wav", sr=SAMPLE_RATE)
    y = preprocess_waveform(y, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=30)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=160, n_mels=80)
    db = librosa.power_to_db(mel, ref=np.max)
    active = np.where(db.max(axis=0) > db.max() - 30)[0]
    if len(active) > 4:
        db = db[:, max(0, active[0] - 1) : active[-1] + 2]
    fig, ax = _fig(3.6, 2.6)
    ax.imshow(db, origin="lower", aspect="auto", cmap=color, vmin=-80, vmax=0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    _save(fig, name)


def dft_photo() -> None:
    y, sr = load_audio(DEMO_DIR / "yes.wav", sr=SAMPLE_RATE)
    y = preprocess_waveform(y, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=30)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=160, n_mels=96)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    active = np.where(log_mel.max(axis=0) > log_mel.max() - 30)[0]
    if len(active) > 4:
        log_mel = log_mel[:, max(0, active[0] - 1) : active[-1] + 2]
    vmin = float(log_mel.min() - 1)
    vmax = float(log_mel.max())
    fig, ax = _fig(4.4, 3.0)
    ax.imshow(log_mel, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    _save(fig, "dft_photo.png")


def dwt_pyramid() -> None:
    y, sr = load_audio(DEMO_DIR / "yes.wav", sr=SAMPLE_RATE)
    y = preprocess_waveform(y, sr=sr)
    analysis = dwt_analysis(y)
    fig, axes = plt.subplots(len(analysis.coefficients), 1, figsize=(4.4, 3.0))
    fig.patch.set_facecolor(BG)
    colors = [WHITE] + [TEAL] * (len(analysis.coefficients) - 1)
    for idx, (ax, coeff, color) in enumerate(zip(axes, analysis.coefficients, colors)):
        ax.set_facecolor(BG)
        x = np.linspace(0, 1, len(coeff))
        ax.plot(x, coeff, color=color, linewidth=0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.margins(x=0)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0.08)
    fig.savefig(OUT / "dwt_pyramid.png", dpi=200, facecolor=BG)
    plt.close(fig)
    print("[asset] dwt_pyramid.png")


def qr_card() -> None:
    qr = qrcode.QRCode(version=None, box_size=14, border=2)
    qr.add_data(APP_URL)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#08111d", back_color="white")
    img.save(OUT / "qr_app.png")
    print("[asset] qr_app.png")


def main() -> None:
    spectrogram("left", "left_spec.png")
    spectrogram("right", "right_spec.png")
    spectrogram("yes", "yes_spec.png", color="viridis")
    dft_photo()
    dwt_pyramid()
    qr_card()
    print(f"[promo-assets] -> {OUT}")


if __name__ == "__main__":
    main()
