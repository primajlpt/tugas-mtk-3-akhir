#!/usr/bin/env python
"""Extract DFT and DWT features for every clip in the manifest."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import audio_quality, load_audio, preprocess_waveform  # noqa: E402
from src.config import (  # noqa: E402
    DATA_PROCESSED,
    DWT_LEVEL,
    DWT_WAVELET,
    FRAME_LENGTH,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)
from src.data import load_manifest  # noqa: E402
from src.features_dft import dft_features, dft_feature_names  # noqa: E402
from src.features_dwt import dwt_features, dwt_feature_names  # noqa: E402


def process_row(row: dict) -> dict:
    y, sr = load_audio(row["abs_path"], sr=SAMPLE_RATE)
    y = preprocess_waveform(y, sr=sr)
    dft, dft_names = dft_features(y, sr=sr)
    dwt, dwt_names = dwt_features(y, wavelet=DWT_WAVELET, level=DWT_LEVEL)
    quality = audio_quality(y, sr=sr)
    return {
        "dft": dft,
        "dwt": dwt,
        "dft_names": dft_names,
        "dwt_names": dwt_names,
        "quality": quality,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke tests.")
    args = parser.parse_args()

    manifest = load_manifest()
    if args.limit:
        manifest = manifest.head(args.limit).copy()
    print(f"[features] {len(manifest)} clips")

    started = time.perf_counter()
    rows = manifest.to_dict("records")
    results = Parallel(n_jobs=args.n_jobs, batch_size=32, verbose=5)(
        delayed(process_row)(row) for row in tqdm(rows, desc="extract")
    )
    elapsed = time.perf_counter() - started

    X_dft = np.vstack([r["dft"] for r in results]).astype(np.float32)
    X_dwt = np.vstack([r["dwt"] for r in results]).astype(np.float32)
    dft_names = results[0]["dft_names"]
    dwt_names = results[0]["dwt_names"]
    qualities = pd.DataFrame([r["quality"] for r in results])

    base = {
        "y": manifest["label_idx"].to_numpy(dtype=np.int16),
        "labels": manifest["label"].to_numpy(),
        "split": manifest["split"].to_numpy(),
        "speaker": manifest["speaker"].to_numpy(),
        "paths": manifest["path"].to_numpy(),
    }
    np.savez_compressed(DATA_PROCESSED / "features_dft.npz", X=X_dft, **base)
    np.savez_compressed(DATA_PROCESSED / "features_dwt.npz", X=X_dwt, **base)
    np.savez_compressed(DATA_PROCESSED / "features_fusion.npz", X=np.hstack([X_dft, X_dwt]), **base)

    meta = {
        "n_samples": int(len(manifest)),
        "elapsed_seconds": round(elapsed, 2),
        "seconds_per_clip": round(elapsed / max(len(manifest), 1), 4),
        "dft": {
            "n_features": int(X_dft.shape[1]),
            "names": dft_names,
            "n_fft": N_FFT,
            "frame_length": FRAME_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_mels": N_MELS,
            "sample_rate": SAMPLE_RATE,
        },
        "dwt": {
            "n_features": int(X_dwt.shape[1]),
            "names": dwt_names,
            "wavelet": DWT_WAVELET,
            "level": DWT_LEVEL,
        },
        "quality": {
            "duration_mean": float(qualities["duration_s"].mean()),
            "duration_min": float(qualities["duration_s"].min()),
            "duration_max": float(qualities["duration_s"].max()),
            "rms_mean": float(qualities["rms"].mean()),
            "clipping_mean": float(qualities["clipping_ratio"].mean()),
        },
    }
    (DATA_PROCESSED / "feature_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    qualities.to_csv(DATA_PROCESSED / "audio_quality.csv", index=False)
    print(f"[features] DFT {X_dft.shape} | DWT {X_dwt.shape} | {elapsed:.1f}s")


if __name__ == "__main__":
    main()
