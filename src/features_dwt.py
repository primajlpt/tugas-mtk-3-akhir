"""Discrete Wavelet Transform (DWT) feature extraction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pywt
from scipy.stats import kurtosis, skew

from .config import DWT_LEVEL, DWT_WAVELET


@dataclass
class DWTAnalysis:
    coefficients: List[np.ndarray]
    labels: List[str]
    energies: np.ndarray
    relative_energies: np.ndarray


def _band_labels(level: int) -> List[str]:
    # wavedec returns [cA_n, cD_n, cD_(n-1), ..., cD_1]
    return [f"cA{level}"] + [f"cD{i}" for i in range(level, 0, -1)]


def dwt_analysis(
    y: np.ndarray,
    wavelet: str = DWT_WAVELET,
    level: int = DWT_LEVEL,
) -> DWTAnalysis:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        raise ValueError("Empty waveform")
    max_level = pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len)
    level = max(1, min(level, max_level))
    coefficients = pywt.wavedec(y, wavelet=wavelet, level=level, mode="periodization")
    energies = np.asarray([float(np.sum(np.square(c))) for c in coefficients], dtype=np.float64)
    total = float(np.sum(energies) + 1e-12)
    return DWTAnalysis(
        coefficients=[np.asarray(c, dtype=np.float32) for c in coefficients],
        labels=_band_labels(level),
        energies=energies,
        relative_energies=energies / total,
    )


def _entropy(values: np.ndarray) -> float:
    power = np.square(np.asarray(values, dtype=np.float64))
    total = float(np.sum(power) + 1e-12)
    p = power / total
    return float(-np.sum(p * np.log2(p + 1e-12)))


N_TIME_SEGMENTS = 8


def dwt_feature_names(level: int = DWT_LEVEL) -> List[str]:
    names: List[str] = []
    for label in _band_labels(level):
        names += [
            f"{label}_energy",
            f"{label}_relative_energy",
            f"{label}_std",
            f"{label}_mean_abs",
            f"{label}_max_abs",
            f"{label}_entropy",
            f"{label}_kurtosis",
            f"{label}_skew",
        ]
    for label in _band_labels(level):
        names += [f"{label}_seg{i:02d}_rel_energy" for i in range(N_TIME_SEGMENTS)]
    return names


def dwt_features_from_analysis(analysis: DWTAnalysis) -> np.ndarray:
    values: List[float] = []
    total = float(np.sum(analysis.energies) + 1e-12)
    for coeff, energy in zip(analysis.coefficients, analysis.energies):
        c = np.asarray(coeff, dtype=np.float64)
        abs_c = np.abs(c)
        values.extend(
            [
                float(energy),
                float(energy / total),
                float(np.std(c)),
                float(np.mean(abs_c)),
                float(np.max(abs_c)) if abs_c.size else 0.0,
                _entropy(c),
                float(kurtosis(c, fisher=True, bias=False)) if c.size > 3 else 0.0,
                float(skew(c, bias=False)) if c.size > 2 else 0.0,
            ]
        )
    segment_values: List[float] = []
    for coeff in analysis.coefficients:
        c = np.asarray(coeff, dtype=np.float64)
        edges = np.linspace(0, len(c), N_TIME_SEGMENTS + 1).astype(int)
        energies = np.asarray(
            [float(np.sum(np.square(c[edges[i] : edges[i + 1]]))) for i in range(N_TIME_SEGMENTS)],
            dtype=np.float64,
        )
        total_band = float(np.sum(energies) + 1e-12)
        segment_values.extend((energies / total_band).tolist())
    vector = np.asarray(values + segment_values, dtype=np.float32)
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


def dwt_features(
    y: np.ndarray,
    wavelet: str = DWT_WAVELET,
    level: int = DWT_LEVEL,
) -> Tuple[np.ndarray, List[str]]:
    analysis = dwt_analysis(y, wavelet=wavelet, level=level)
    return dwt_features_from_analysis(analysis), dwt_feature_names(level)
