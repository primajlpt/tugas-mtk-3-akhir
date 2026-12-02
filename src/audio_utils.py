"""Audio loading, validation, and preprocessing helpers."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

from .config import NUM_SAMPLES, SAMPLE_RATE


class AudioValidationError(ValueError):
    """Raised when an uploaded file cannot be used as a valid audio clip."""


def load_audio(path: str | Path | io.BytesIO, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Load mono audio at the project sampling rate.

    Supports common formats handled by libsndfile/audioread. Raises a friendly
    error for unsupported or empty files.
    """
    try:
        y, loaded_sr = librosa.load(path, sr=sr, mono=True)
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        raise AudioValidationError(
            "File audio tidak dapat dibaca. Gunakan WAV/FLAC/OGG mono atau stereo."
        ) from exc

    if y.size == 0:
        raise AudioValidationError("File audio kosong.")
    if not np.isfinite(y).all():
        raise AudioValidationError("Audio mengandung nilai tidak valid (NaN/Inf).")
    if loaded_sr != sr:
        y = librosa.resample(y, orig_sr=loaded_sr, target_sr=sr)
    return y.astype(np.float32), sr


def preprocess_waveform(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    top_db: float = 30.0,
    normalize: bool = True,
) -> np.ndarray:
    """Trim silence, pad/truncate to one second, and peak-normalize."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        raise AudioValidationError("Audio kosong setelah dibaca.")

    # Remove leading/trailing near-silence; keep at least a short segment.
    try:
        trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        if trimmed.size >= int(0.05 * sr):
            y = trimmed
    except Exception:  # noqa: BLE001 - trimming is best-effort
        pass

    if y.size < NUM_SAMPLES:
        y = np.pad(y, (0, NUM_SAMPLES - y.size), mode="constant")
    else:
        y = y[:NUM_SAMPLES]

    if normalize:
        peak = float(np.max(np.abs(y)))
        if peak > 1e-8:
            y = (y / peak) * 0.95
    return y.astype(np.float32)


def audio_quality(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict:
    """Return simple quality indicators for the dashboard."""
    y = np.asarray(y, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
    peak = float(np.max(np.abs(y)) + 1e-12)
    clipping = float(np.mean(np.abs(y) >= 0.999))
    duration = len(y) / sr
    return {
        "duration_s": round(duration, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 4),
        "clipping_ratio": round(clipping, 5),
        "sampling_rate": sr,
    }


def write_wav(path: str | Path, y: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Write a float waveform to a 16-bit PCM WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(y, dtype=np.float32), sr, subtype="PCM_16")
    return path


def wav_bytes(y: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Serialize a waveform to WAV bytes for st.audio."""
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(y, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()
