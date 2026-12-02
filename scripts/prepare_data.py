#!/usr/bin/env python
"""Extract Speech Commands and build a balanced, speaker-aware manifest."""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASSES,
    DATA_PROCESSED,
    DATA_RAW,
    MAX_TEST_PER_CLASS,
    MAX_TRAIN_PER_CLASS,
    MAX_VAL_PER_CLASS,
)
from src.data import build_manifest, manifest_summary, save_manifest  # noqa: E402


def extract_dataset(archive: Path, target: Path, force: bool = False) -> None:
    marker = target / "yes"
    if marker.exists() and not force:
        print(f"[skip] Dataset sudah ada di {target}")
        return
    if not archive.exists():
        raise FileNotFoundError(f"Arsip tidak ditemukan: {archive}")
    target.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {archive} -> {target}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target)
    print("[extract] selesai")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DATA_RAW / "speech_commands_v0.02.tar.gz")
    parser.add_argument("--target", type=Path, default=DATA_RAW / "speech_commands")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-train", type=int, default=MAX_TRAIN_PER_CLASS)
    parser.add_argument("--max-val", type=int, default=MAX_VAL_PER_CLASS)
    parser.add_argument("--max-test", type=int, default=MAX_TEST_PER_CLASS)
    args = parser.parse_args()

    extract_dataset(args.archive, args.target, force=args.force)
    manifest = build_manifest(
        raw_dir=DATA_RAW,
        classes=CLASSES,
        max_train=args.max_train,
        max_val=args.max_val,
        max_test=args.max_test,
    )
    path = save_manifest(manifest)
    summary = manifest_summary(manifest)
    print(f"[manifest] {path}")
    print(f"[manifest] total={summary['total']} speakers={summary['speakers']}")
    print(summary["counts"].to_string())
    (DATA_PROCESSED / "manifest_summary.json").write_text(
        json.dumps(
            {
                "total": summary["total"],
                "splits": summary["splits"],
                "speakers": summary["speakers"],
                "counts": summary["counts"].to_dict(),
                "classes": CLASSES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
