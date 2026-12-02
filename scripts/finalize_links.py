#!/usr/bin/env python
"""Fill publication links into README/SUBMISSION and rebuild poster + report.

Usage:
    GITHUB_USER=primahasan python scripts/finalize_links.py
    GITHUB_USER=primahasan VIDEO_URL=https://youtu.be/xxxx python scripts/finalize_links.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("GITHUB_USER", "").strip()
REPO = os.environ.get("REPO_NAME", "tugas-mtk-3-akhir").strip()

if not USER:
    sys.exit("Set GITHUB_USER terlebih dahulu, mis. GITHUB_USER=primahasan")

REPO_URL = os.environ.get("REPO_URL", f"https://github.com/{USER}/{REPO}")
APP_URL = os.environ.get("APP_URL", f"https://{USER}-{REPO}.streamlit.app")
VIDEO_URL = os.environ.get("VIDEO_URL", "https://youtu.be/VIDEO_ID")

REPLACEMENTS = {
    "https://github.com/USERNAME/tugas-mtk-3-akhir": REPO_URL,
    "https://USERNAME-tugas-mtk-3-akhir.streamlit.app": APP_URL,
    "https://youtu.be/VIDEO_ID": VIDEO_URL,
}

for name in ("README.md", "SUBMISSION.md"):
    path = ROOT / name
    text = path.read_text(encoding="utf-8")
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    text = re.sub(r"<POSTER_URL>", f"{REPO_URL}/blob/main/reports/Poster_Tugas_Matematika3_2126640012.pdf", text)
    text = re.sub(r"<LAPORAN_URL>", f"{REPO_URL}/blob/main/reports/Laporan_Tugas_Matematika3_2126640012.pdf", text)
    text = re.sub(r"<VIDEO_URL>", VIDEO_URL, text)
    text = re.sub(r"<APP_URL>", APP_URL, text)
    text = re.sub(r"<REPO_URL>", REPO_URL, text)
    path.write_text(text, encoding="utf-8")
    print(f"[links] {name}")

env = os.environ | {"REPO_URL": REPO_URL, "APP_URL": APP_URL, "VIDEO_URL": VIDEO_URL}
for script in ("scripts/build_poster.py", "scripts/build_report.py"):
    print(f"[build] {script}")
    subprocess.run([sys.executable, str(ROOT / script)], check=True, env=env)

# Convert the DOCX report to PDF with the same links baked in.
docx = ROOT / "reports" / "Laporan_Tugas_Matematika3_2126640012.docx"
print("[build] DOCX -> PDF")
subprocess.run(
    ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
    check=True,
    capture_output=True,
)

print("[done]")
print(f"  repo : {REPO_URL}")
print(f"  app  : {APP_URL}")
print(f"  video: {VIDEO_URL}")
