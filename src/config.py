"""Project-wide paths and constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
METRICS_DIR = ARTIFACTS / "metrics"
FIGURES_DIR = ARTIFACTS / "figures"
DEMO_DIR = ARTIFACTS / "demo"
HISTORY_DIR = ARTIFACTS / "history"
ASSETS_DIR = ROOT / "assets"
REPORTS_DIR = ROOT / "reports"

for _path in (
    DATA_RAW,
    DATA_PROCESSED,
    ARTIFACTS,
    MODELS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
    DEMO_DIR,
    HISTORY_DIR,
    ASSETS_DIR,
    REPORTS_DIR,
):
    _path.mkdir(parents=True, exist_ok=True)

# Audio / dataset
SAMPLE_RATE = 16_000
DURATION_SECONDS = 1.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SECONDS)

CLASSES = [
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
]
CLASS_TO_INDEX = {label: idx for idx, label in enumerate(CLASSES)}
INDEX_TO_CLASS = {idx: label for label, idx in CLASS_TO_INDEX.items()}

# Balanced subset for a one-day build. Increase if compute allows.
MAX_TRAIN_PER_CLASS = 2500
MAX_VAL_PER_CLASS = 300
MAX_TEST_PER_CLASS = 400
RANDOM_SEED = 42

# DSP parameters
FRAME_LENGTH = 400  # 25 ms at 16 kHz
HOP_LENGTH = 160  # 10 ms at 16 kHz
N_FFT = 512
N_MELS = 40
DWT_WAVELET = "db4"
DWT_LEVEL = 6

# Model
# Compact yet accurate configuration: fits comfortably in a 1 GB
# Streamlit Community Cloud instance (the 400-tree unlimited-depth
# variant needs >1 GB of RAM just to load one model).
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 16,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "n_jobs": -1,
    "random_state": RANDOM_SEED,
}

# Presentation
STUDENT_NAME = "Prima Aldrin Hasan"
STUDENT_NRP = "2126640012"
LECTURER_NAME = "Ronny Susetyoko, S.Si., M.Si."
LECTURER_NIP = "197112111995011001"
COURSE = "Matematika 3"
PROGRAM = "D4 Teknik Elektronika"
INSTITUTION = "Politeknik Elektronika Negeri Surabaya"
ASSIGNMENT_CODE = "SOAL RPL 26.12"
PROJECT_TITLE = "Perbandingan DFT dan DWT pada Pengenalan Kata Pendek"
PROJECT_SUBTITLE = "Studi komparatif representasi fitur DFT/FFT dan DWT dengan klasifikasi Random Forest"
