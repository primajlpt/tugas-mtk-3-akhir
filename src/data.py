"""Dataset manifest construction for Speech Commands."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd

from .config import (
    CLASS_TO_INDEX,
    CLASSES,
    DATA_PROCESSED,
    DATA_RAW,
    MAX_TEST_PER_CLASS,
    MAX_TRAIN_PER_CLASS,
    MAX_VAL_PER_CLASS,
    RANDOM_SEED,
)

MANIFEST_PATH = DATA_PROCESSED / "manifest.csv"


def _read_list(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.strip()
    }


def _speaker_id(filename: str) -> str:
    return filename.split("_", 1)[0]


def build_manifest(
    raw_dir: Path | str = DATA_RAW,
    classes: Iterable[str] = CLASSES,
    max_train: int = MAX_TRAIN_PER_CLASS,
    max_val: int = MAX_VAL_PER_CLASS,
    max_test: int = MAX_TEST_PER_CLASS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    dataset_dir = raw_dir / "speech_commands"
    if not dataset_dir.exists():
        # Accept an extracted directory directly under data/raw as well.
        candidates = [p for p in raw_dir.iterdir() if p.is_dir() and (p / "yes").exists()]
        if candidates:
            dataset_dir = candidates[0]
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset Speech Commands belum diekstrak di {dataset_dir}. "
            "Jalankan scripts/prepare_data.py terlebih dahulu."
        )

    validation = _read_list(dataset_dir / "validation_list.txt")
    testing = _read_list(dataset_dir / "testing_list.txt")
    classes = list(classes)
    rows: List[dict] = []

    for label in classes:
        label_dir = dataset_dir / label
        if not label_dir.exists():
            raise FileNotFoundError(f"Kelas '{label}' tidak ditemukan di {label_dir}")
        for wav_path in sorted(label_dir.glob("*.wav")):
            rel = wav_path.relative_to(dataset_dir).as_posix()
            if rel in testing:
                split = "test"
            elif rel in validation:
                split = "validation"
            else:
                split = "train"
            rows.append(
                {
                    "path": rel,
                    "abs_path": str(wav_path),
                    "label": label,
                    "label_idx": CLASS_TO_INDEX[label],
                    "split": split,
                    "speaker": _speaker_id(wav_path.name),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Manifest kosong. Periksa struktur dataset.")

    caps = {"train": max_train, "validation": max_val, "test": max_test}
    sampled: List[pd.DataFrame] = []
    for split, cap in caps.items():
        subset = df[df["split"] == split]
        parts = []
        for label in classes:
            part = subset[subset["label"] == label]
            if len(part) > cap:
                part = part.sample(n=cap, random_state=seed)
            parts.append(part)
        split_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if not split_df.empty:
            split_df = split_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        sampled.append(split_df)

    manifest = pd.concat(sampled, ignore_index=True)
    manifest = manifest.sort_values(["split", "label", "path"]).reset_index(drop=True)
    return manifest


def save_manifest(manifest: pd.DataFrame, path: Path | str = MANIFEST_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    return path


def load_manifest(path: Path | str = MANIFEST_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest tidak ditemukan: {path}. Jalankan scripts/prepare_data.py."
        )
    return pd.read_csv(path)


def manifest_summary(manifest: pd.DataFrame) -> dict:
    counts = (
        manifest.groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASSES, fill_value=0)
    )
    return {
        "total": int(len(manifest)),
        "splits": {split: int((manifest["split"] == split).sum()) for split in ["train", "validation", "test"]},
        "speakers": int(manifest["speaker"].nunique()),
        "counts": counts,
    }
