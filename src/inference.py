"""Model loading and inference for the dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np

from .audio_utils import load_audio, preprocess_waveform
from .config import CLASSES, MODELS_DIR, SAMPLE_RATE
from .features_dft import dft_features
from .features_dwt import dwt_features

MODEL_FILES = {
    "dft": MODELS_DIR / "dft_rf.joblib",
    "dwt": MODELS_DIR / "dwt_rf.joblib",
    "fusion": MODELS_DIR / "fusion_rf.joblib",
}


def models_available() -> bool:
    return all(path.exists() for path in MODEL_FILES.values())


def load_models() -> Dict[str, object]:
    models = {}
    for name, path in MODEL_FILES.items():
        if path.exists():
            models[name] = joblib.load(path)
    return models


def extract_all_features(y: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, np.ndarray]:
    dft, _ = dft_features(y, sr=sr)
    dwt, _ = dwt_features(y)
    return {"dft": dft, "dwt": dwt, "fusion": np.concatenate([dft, dwt])}


def predict_waveform(
    y: np.ndarray,
    models: Optional[Dict[str, object]] = None,
    sr: int = SAMPLE_RATE,
) -> Dict[str, dict]:
    """Return per-model class probabilities for one waveform."""
    models = models or load_models()
    if not models:
        raise RuntimeError("Model belum tersedia. Jalankan scripts/train_models.py.")
    features = extract_all_features(y, sr=sr)
    output: Dict[str, dict] = {}
    for name, model in models.items():
        x = features[name].reshape(1, -1)
        proba = model.predict_proba(x)[0]
        order = np.argsort(proba)[::-1]
        output[name] = {
            "prediction": CLASSES[int(order[0])],
            "confidence": float(proba[order[0]]),
            "probabilities": {CLASSES[int(i)]: float(proba[i]) for i in range(len(CLASSES))},
            "top3": [
                {"label": CLASSES[int(i)], "probability": float(proba[i])}
                for i in order[:3]
            ],
        }
    return output


def predict_file(path: str | Path, models: Optional[Dict[str, object]] = None) -> Dict[str, dict]:
    y, sr = load_audio(path, sr=SAMPLE_RATE)
    y = preprocess_waveform(y, sr=sr)
    return predict_waveform(y, models=models, sr=sr)
