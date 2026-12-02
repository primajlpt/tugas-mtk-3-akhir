#!/usr/bin/env python
"""Small parameter sweep for the report and dashboard."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_PROCESSED, FIGURES_DIR, METRICS_DIR, RF_PARAMS  # noqa: E402
from src.plots import plot_experiment_curve  # noqa: E402

FEATURE_FILES = {
    "dft": DATA_PROCESSED / "features_dft.npz",
    "dwt": DATA_PROCESSED / "features_dwt.npz",
}


def main() -> None:
    rows = []
    for name, path in FEATURE_FILES.items():
        data = np.load(path, allow_pickle=True)
        X = data["X"]
        y = data["y"].astype(int)
        split = data["split"].astype(str)
        train = split == "train"
        test = split == "test"
        for n_estimators in [50, 100, 150, 200]:
            params = dict(RF_PARAMS)
            params["n_estimators"] = n_estimators
            model = RandomForestClassifier(**params)
            started = time.perf_counter()
            model.fit(X[train], y[train])
            elapsed = time.perf_counter() - started
            pred = model.predict(X[test])
            rows.append(
                {
                    "model": name,
                    "parameter": "n_estimators",
                    "value": n_estimators,
                    "accuracy": float(accuracy_score(y[test], pred)),
                    "macro_f1": float(f1_score(y[test], pred, average="macro", zero_division=0)),
                    "train_time_s": round(float(elapsed), 2),
                }
            )
            print(f"[exp] {name} n_estimators={n_estimators} acc={rows[-1]['accuracy']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "experiments.csv", index=False)
    plot_experiment_curve(
        df,
        x="value",
        y="macro_f1",
        hue="model",
        title="Pengaruh Jumlah Pohon Random Forest",
        xlabel="n_estimators",
        ylabel="Macro F1",
        path=FIGURES_DIR / "experiment_n_estimators.png",
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
