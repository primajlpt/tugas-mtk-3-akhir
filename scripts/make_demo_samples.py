#!/usr/bin/env python
"""Copy one representative test clip per class into artifacts/demo."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_utils import load_audio, preprocess_waveform, write_wav  # noqa: E402
from src.config import CLASSES, DEMO_DIR  # noqa: E402
from src.data import load_manifest  # noqa: E402


def main() -> None:
    manifest = load_manifest()
    test = manifest[manifest["split"] == "test"]
    index = {}
    for label in CLASSES:
        row = test[test["label"] == label].iloc[0]
        y, sr = load_audio(row["abs_path"])
        y = preprocess_waveform(y, sr=sr)
        out = DEMO_DIR / f"{label}.wav"
        write_wav(out, y, sr=sr)
        index[label] = {
            "file": out.name,
            "source": row["path"],
            "true_label": label,
            "speaker": row["speaker"],
        }
    (DEMO_DIR / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"[demo] {len(index)} files -> {DEMO_DIR}")


if __name__ == "__main__":
    main()
