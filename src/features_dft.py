"""DFT/FFT-based feature extraction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import librosa
import numpy as np

from .config import (
    FRAME_LENGTH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)

DESCRIPTOR_NAMES = [
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
    "spectral_flux",
    "rms",
    "zcr",
]


@dataclass
class DFTAnalysis:
    magnitude: np.ndarray
    power: np.ndarray
    mel_power: np.ndarray
    log_mel: np.ndarray
    frequencies: np.ndarray
    times: np.ndarray
    descriptors: Dict[str, np.ndarray]


def _mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    return librosa.filters.mel(
        sr=sr,
        n_fft=n_fft,
        n_mels=n_mels,
        fmin=20.0,
        fmax=sr / 2.0,
        htk=False,
        norm="slaney",
    )


def dft_analysis(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = FRAME_LENGTH,
    n_mels: int = N_MELS,
) -> DFTAnalysis:
    """Compute STFT/DFT magnitude, mel power, and frame-level descriptors."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        raise ValueError("Empty waveform")

    stft = librosa.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
        pad_mode="reflect",
    )
    magnitude = np.abs(stft).astype(np.float32)
    power = np.square(magnitude).astype(np.float32)
    mel_basis = _mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_power = (mel_basis @ power).astype(np.float32)
    log_mel = np.log(mel_power + 1e-10).astype(np.float32)

    centroid = librosa.feature.spectral_centroid(S=magnitude, sr=sr).reshape(-1)
    bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=sr).reshape(-1)
    rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=sr, roll_percent=0.85).reshape(-1)
    flatness = librosa.feature.spectral_flatness(S=magnitude).reshape(-1)
    rms = librosa.feature.rms(S=magnitude, frame_length=n_fft).reshape(-1)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=win_length, hop_length=hop_length).reshape(-1)

    # Spectral flux: L2 difference between adjacent magnitude frames.
    if magnitude.shape[1] > 1:
        flux = np.sqrt(np.sum(np.diff(magnitude, axis=1) ** 2, axis=0))
        flux = np.pad(flux, (1, 0), mode="constant")
    else:
        flux = np.zeros(magnitude.shape[1], dtype=np.float32)

    # Align descriptor lengths (librosa may differ by one frame at boundaries).
    n_frames = magnitude.shape[1]
    descriptors = {
        "spectral_centroid": centroid[:n_frames],
        "spectral_bandwidth": bandwidth[:n_frames],
        "spectral_rolloff": rolloff[:n_frames],
        "spectral_flatness": flatness[:n_frames],
        "spectral_flux": flux[:n_frames],
        "rms": rms[:n_frames],
        "zcr": zcr[:n_frames],
    }
    for key, value in descriptors.items():
        if value.size < n_frames:
            descriptors[key] = np.pad(value, (0, n_frames - value.size), mode="edge")

    return DFTAnalysis(
        magnitude=magnitude,
        power=power,
        mel_power=mel_power,
        log_mel=log_mel,
        frequencies=librosa.fft_frequencies(sr=sr, n_fft=n_fft),
        times=librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length),
        descriptors=descriptors,
    )


N_TIME_BINS = 16


def _pool_time(matrix: np.ndarray, n_bins: int = N_TIME_BINS) -> np.ndarray:
    """Average-pool a (features, time) matrix into a fixed number of bins."""
    n_frames = matrix.shape[1]
    if n_frames == 0:
        return np.zeros(matrix.shape[0] * n_bins, dtype=np.float32)
    edges = np.linspace(0, n_frames, n_bins + 1).astype(int)
    pooled: List[np.ndarray] = []
    for i in range(n_bins):
        segment = matrix[:, edges[i] : edges[i + 1]]
        pooled.append(segment.mean(axis=1) if segment.size else np.zeros(matrix.shape[0], dtype=np.float32))
    return np.concatenate(pooled).astype(np.float32)


def dft_feature_names(n_mels: int = N_MELS) -> List[str]:
    names: List[str] = []
    for t in range(N_TIME_BINS):
        names += [f"mel_{i:02d}_t{t:02d}" for i in range(n_mels)]
    names += [f"mel_{i:02d}_mean" for i in range(n_mels)]
    names += [f"mel_{i:02d}_std" for i in range(n_mels)]
    for descriptor in DESCRIPTOR_NAMES:
        names += [f"{descriptor}_mean", f"{descriptor}_std"]
    return names


def dft_features_from_analysis(analysis: DFTAnalysis) -> np.ndarray:
    """Aggregate frame-level DFT features into one clip-level vector."""
    mel_pooled = _pool_time(analysis.log_mel)
    mel_mean = analysis.log_mel.mean(axis=1)
    mel_std = analysis.log_mel.std(axis=1)
    descriptor_values: List[float] = []
    for descriptor in DESCRIPTOR_NAMES:
        values = analysis.descriptors[descriptor]
        descriptor_values.extend([float(np.mean(values)), float(np.std(values))])
    vector = np.concatenate(
        [
            mel_pooled.astype(np.float32),
            mel_mean.astype(np.float32),
            mel_std.astype(np.float32),
            np.asarray(descriptor_values, dtype=np.float32),
        ]
    )
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


def dft_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = FRAME_LENGTH,
    n_mels: int = N_MELS,
) -> Tuple[np.ndarray, List[str]]:
    analysis = dft_analysis(y, sr=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mels)
    return dft_features_from_analysis(analysis), dft_feature_names(n_mels)
