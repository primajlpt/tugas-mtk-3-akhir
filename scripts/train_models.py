#!/usr/bin/env python
"""Train and evaluate Random Forest models on DFT, DWT, and fusion features."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS,
    CLASSES,
    DATA_PROCESSED,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RF_PARAMS,
)
from src.plots import (  # noqa: E402
    plot_confusion,
    plot_feature_importance,
    plot_metrics_bar,
    plot_per_class_f1,
)

MODEL_NAMES = ["dft", "dwt", "fusion"]
FEATURE_FILES = {
    "dft": DATA_PROCESSED / "features_dft.npz",
    "dwt": DATA_PROCESSED / "features_dwt.npz",
    "fusion": DATA_PROCESSED / "features_fusion.npz",
}


def load_feature_data(name: str) -> dict:
    path = FEATURE_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Fitur {name} belum ada: {path}")
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def train_one(name: str, feature_meta: dict) -> dict:
    data = load_feature_data(name)
    X = data["X"]
    y = data["y"].astype(int)
    split = data["split"].astype(str)
    train_mask = split == "train"
    val_mask = split == "validation"
    test_mask = split == "test"

    model = RandomForestClassifier(**RF_PARAMS)
    started = time.perf_counter()
    model.fit(X[train_mask], y[train_mask])
    train_time = time.perf_counter() - started

    predictions = {}
    for split_name, mask in [("train", train_mask), ("validation", val_mask), ("test", test_mask)]:
        pred = model.predict(X[mask])
        predictions[split_name] = pred

    test_pred = predictions["test"]
    y_test = y[test_mask]
    y_val = y[val_mask]
    val_pred = predictions["validation"]

    # Inference latency: median over a few runs of 200 clips.
    sample = X[test_mask][:200]
    timings = []
    for _ in range(5):
        t0 = time.perf_counter()
        model.predict(sample)
        timings.append((time.perf_counter() - t0) / max(len(sample), 1) * 1000)
    latency_ms = float(np.median(timings))

    report = classification_report(
        y_test,
        test_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(METRICS_DIR / f"classification_report_{name}.csv")

    cm = confusion_matrix(y_test, test_pred, labels=list(range(len(CLASSES))))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(METRICS_DIR / f"confusion_{name}.csv")
    plot_confusion(cm, CLASSES, f"Confusion Matrix — {name.upper()}", FIGURES_DIR / f"confusion_{name}.png")

    names = feature_meta[name]["names"]
    importance = pd.DataFrame({"feature": names, "importance": model.feature_importances_})
    importance.sort_values("importance", ascending=False).to_csv(
        METRICS_DIR / f"feature_importance_{name}.csv", index=False
    )
    plot_feature_importance(names, model.feature_importances_, f"Feature Importance — {name.upper()}", FIGURES_DIR / f"importance_{name}.png")

    joblib.dump(model, MODELS_DIR / f"{name}_rf.joblib", compress=3)
    pd.DataFrame(
        {
            "path": data["paths"][test_mask],
            "label": data["labels"][test_mask],
            "speaker": data["speaker"][test_mask],
            "prediction": [CLASSES[i] for i in test_pred],
            "correct": (test_pred == y_test).astype(int),
        }
    ).to_csv(METRICS_DIR / f"predictions_test_{name}.csv", index=False)

    metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "macro_f1": float(f1_score(y_test, test_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
        "val_accuracy": float(accuracy_score(y_val, val_pred)),
        "val_macro_f1": float(f1_score(y_val, val_pred, average="macro", zero_division=0)),
        "train_accuracy": float(accuracy_score(y[train_mask], predictions["train"])),
        "train_time_s": round(float(train_time), 3),
        "latency_ms_per_clip": round(latency_ms, 4),
        "n_features": int(X.shape[1]),
        "n_train": int(train_mask.sum()),
        "n_validation": int(val_mask.sum()),
        "n_test": int(test_mask.sum()),
        "params": {k: v for k, v in RF_PARAMS.items() if k not in {"n_jobs"}},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    return {
        "name": name,
        "metrics": metrics,
        "report_df": report_df,
        "model": model,
        "test_pred": test_pred,
        "y_test": y_test,
    }


def mcnemar(dft_pred: np.ndarray, dwt_pred: np.ndarray, y_true: np.ndarray) -> dict:
    correct_dft = dft_pred == y_true
    correct_dwt = dwt_pred == y_true
    b = int(np.sum(correct_dft & ~correct_dwt))
    c = int(np.sum(~correct_dft & correct_dwt))
    if b + c == 0:
        stat, p_value = 0.0, 1.0
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = float(1 - chi2.cdf(stat, df=1))
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(p_value)}


def main() -> None:
    feature_meta_raw = json.loads((DATA_PROCESSED / "feature_meta.json").read_text())
    feature_meta = {
        "dft": feature_meta_raw["dft"],
        "dwt": feature_meta_raw["dwt"],
        "fusion": {
            "names": feature_meta_raw["dft"]["names"] + feature_meta_raw["dwt"]["names"],
            "n_features": feature_meta_raw["dft"]["n_features"] + feature_meta_raw["dwt"]["n_features"],
        },
    }

    results = {}
    for name in MODEL_NAMES:
        print(f"[train] {name} ...", flush=True)
        result = train_one(name, feature_meta)
        results[name] = result
        m = result["metrics"]
        print(
            f"[train] {name}: acc={m['accuracy']:.4f} macroF1={m['macro_f1']:.4f} "
            f"train={m['train_time_s']:.1f}s latency={m['latency_ms_per_clip']:.3f}ms",
            flush=True,
        )

    reports = {name: results[name]["report_df"] for name in MODEL_NAMES}
    plot_per_class_f1(reports, FIGURES_DIR / "per_class_f1.png")
    plot_metrics_bar({name: results[name]["metrics"] for name in MODEL_NAMES}, FIGURES_DIR / "metrics_comparison.png")

    comparison = mcnemar(results["dft"]["test_pred"], results["dwt"]["test_pred"], results["dft"]["y_test"])
    metrics_payload = {
        "dataset": {
            "name": "Speech Commands v0.02",
            "classes": CLASSES,
            "n_train": results["dft"]["metrics"]["n_train"],
            "n_validation": results["dft"]["metrics"]["n_validation"],
            "n_test": results["dft"]["metrics"]["n_test"],
            "n_features_dft": feature_meta["dft"]["n_features"],
            "n_features_dwt": feature_meta["dwt"]["n_features"],
        },
        "models": {name: results[name]["metrics"] for name in MODEL_NAMES},
        "mcnemar_dft_vs_dwt": comparison,
    }
    (METRICS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Human-readable summary for the report.
    lines = [
        "# Ringkasan Hasil",
        "",
        "| Model | Accuracy | Macro F1 | Val Accuracy | Fitur | Latency (ms/klip) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in MODEL_NAMES:
        m = results[name]["metrics"]
        lines.append(
            f"| {name.upper()} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | "
            f"{m['val_accuracy']:.4f} | {m['n_features']} | {m['latency_ms_per_clip']:.3f} |"
        )
    lines += [
        "",
        f"McNemar DFT vs DWT: b={comparison['b']}, c={comparison['c']}, "
        f"chi2={comparison['statistic']:.3f}, p={comparison['p_value']:.4g}",
    ]
    (METRICS_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("[done] metrics ->", METRICS_DIR / "metrics.json")


if __name__ == "__main__":
    main()
