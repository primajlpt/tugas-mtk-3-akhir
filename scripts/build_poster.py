#!/usr/bin/env python
"""Build an A3 portrait poster (PDF + PNG) for the assignment."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import qrcode
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ASSIGNMENT_CODE,
    CLASSES,
    COURSE,
    DWT_LEVEL,
    DWT_WAVELET,
    FIGURES_DIR,
    INSTITUTION,
    LECTURER_NAME,
    LECTURER_NIP,
    METRICS_DIR,
    PROGRAM,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    REPORTS_DIR,
    STUDENT_NAME,
    STUDENT_NRP,
)

ASSETS = ROOT / "assets"
APP_URL = os.environ.get("APP_URL", "https://USERNAME-tugas-mtk-3-akhir.streamlit.app")
REPO_URL = os.environ.get("REPO_URL", "https://github.com/USERNAME/tugas-mtk-3-akhir")

METRICS = json.loads((METRICS_DIR / "metrics.json").read_text(encoding="utf-8"))
MODELS = METRICS["models"]
DATASET = METRICS["dataset"]
MCNEMAR = METRICS["mcnemar_dft_vs_dwt"]
BEST = max(MODELS, key=lambda key: MODELS[key]["macro_f1"])


def data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def make_qr() -> Path:
    path = ASSETS / "qr_app.png"
    qr = qrcode.QRCode(version=None, box_size=10, border=2)
    qr.add_data(APP_URL)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0b1f33", back_color="white")
    img.save(path)
    return path


def build_html() -> str:
    qr_uri = data_uri(make_qr())
    metrics_img = data_uri(FIGURES_DIR / "metrics_comparison.png")
    confusion_img = data_uri(FIGURES_DIR / "confusion_all.png")
    f1_img = data_uri(FIGURES_DIR / "per_class_f1.png")
    importance_img = data_uri(FIGURES_DIR / "importance_dft.png")

    dft = MODELS["dft"]
    dwt = MODELS["dwt"]
    fusion = MODELS["fusion"]

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<style>
  @page {{ size: 297mm 420mm; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 297mm; height: 420mm; }}
  body {{
    font-family: 'Liberation Sans', 'DejaVu Sans', Arial, sans-serif;
    color: #12263a;
    background: #ffffff;
    padding: 9mm;
    font-size: 10.2pt;
    line-height: 1.38;
  }}
  .poster {{
    width: 100%; height: 100%;
    display: flex; flex-direction: column; gap: 5mm;
  }}
  .header {{
    background: linear-gradient(120deg, #0b1f33 0%, #123c56 55%, #0f6b6d 100%);
    color: white; border-radius: 5mm; padding: 8mm 9mm 7mm;
    position: relative; overflow: hidden;
  }}
  .header:after {{
    content: ""; position: absolute; right: -25mm; bottom: -40mm;
    width: 120mm; height: 120mm; border: 0.6mm solid rgba(255,255,255,0.18);
    border-radius: 50%;
  }}
  .eyebrow {{ font-size: 8pt; letter-spacing: 0.18em; text-transform: uppercase; color: #9fe3df; font-weight: 700; }}
  h1 {{ font-size: 30pt; line-height: 1.05; letter-spacing: -0.02em; margin: 2.5mm 0 2mm; max-width: 235mm; }}
  .subtitle {{ font-size: 11pt; color: #d6e7f2; max-width: 220mm; }}
  .badges {{ display: flex; gap: 2mm; flex-wrap: wrap; margin-top: 4mm; }}
  .badge {{ border: 0.3mm solid rgba(255,255,255,0.3); background: rgba(255,255,255,0.09); border-radius: 999px; padding: 1mm 3mm; font-size: 7.5pt; font-weight: 700; color: #eaf6ff; }}
  .author-row {{ display: flex; justify-content: space-between; align-items: flex-end; margin-top: 5mm; font-size: 9pt; color: #d6e7f2; }}
  .author-row b {{ color: white; font-size: 10.5pt; }}

  .grid {{ display: grid; grid-template-columns: 1.18fr 0.82fr; gap: 5mm; flex: 1; }}
  .col {{ display: flex; flex-direction: column; gap: 4.5mm; }}
  .card {{
    background: #f8fbfe; border: 0.3mm solid #dbe5ef; border-radius: 4mm;
    padding: 4.5mm 5mm; box-shadow: 0 1mm 3mm rgba(18,38,58,0.05);
  }}
  .card h2 {{ font-size: 11.5pt; color: #0b1f33; margin-bottom: 2mm; letter-spacing: -0.01em; }}
  .kicker {{ font-size: 7pt; font-weight: 800; letter-spacing: 0.16em; text-transform: uppercase; color: #0f8b8d; margin-bottom: 1mm; }}
  .card p {{ color: #33475b; font-size: 9.2pt; }}
  .card ul {{ margin: 1mm 0 0 4mm; color: #33475b; font-size: 9pt; }}
  .card li {{ margin-bottom: 0.8mm; }}

  .metric-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 3mm; }}
  .metric {{ background: white; border: 0.3mm solid #dbe5ef; border-radius: 3.5mm; padding: 3.5mm 3mm; text-align: center; }}
  .metric .label {{ font-size: 7.5pt; font-weight: 800; letter-spacing: 0.08em; color: #5b6b7c; text-transform: uppercase; }}
  .metric .value {{ font-size: 25pt; font-weight: 800; color: #0f6b6d; line-height: 1.05; margin: 1mm 0 0.5mm; }}
  .metric .note {{ font-size: 7.2pt; color: #5b6b7c; }}
  .metric.best {{ border-color: #0f8b8d; background: #eaf7f5; }}
  .metric.best .value {{ color: #0b1f33; }}

  .two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3mm; }}
  .method {{ background: white; border-left: 1.2mm solid #0f8b8d; border-radius: 2mm; padding: 3mm 3.5mm; }}
  .method h3 {{ font-size: 9.5pt; margin-bottom: 1mm; color: #0b1f33; }}
  .method p {{ font-size: 8.2pt; color: #4a5d70; }}
  .method.dwt {{ border-left-color: #e9b44c; }}

  .pipeline {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 1.8mm; margin-top: 1mm; }}
  .step {{ background: white; border: 0.3mm solid #dbe5ef; border-radius: 2.5mm; padding: 2.2mm 1.5mm; text-align: center; }}
  .step .num {{ width: 5mm; height: 5mm; border-radius: 50%; background: #eaf4fb; color: #0f6b6d; font-size: 7pt; font-weight: 800; display: flex; align-items: center; justify-content: center; margin: 0 auto 1mm; }}
  .step .name {{ font-size: 6.8pt; font-weight: 700; line-height: 1.2; }}

  .figure {{ width: 100%; display: block; border-radius: 2mm; }}
  .figcap {{ font-size: 7pt; color: #6b7c8f; text-align: center; margin-top: 1.2mm; font-style: italic; }}

  .finding {{ background: #0b1f33; color: white; border-radius: 4mm; padding: 4.5mm 5mm; }}
  .finding h2 {{ color: #9fe3df; font-size: 10.5pt; margin-bottom: 1.5mm; }}
  .finding p {{ color: #d6e7f2; font-size: 9pt; }}
  .finding b {{ color: #ffd98a; }}
  .stat-row {{ display: flex; gap: 3mm; margin-top: 2.5mm; }}
  .stat {{ flex: 1; background: rgba(255,255,255,0.08); border: 0.3mm solid rgba(255,255,255,0.18); border-radius: 2.5mm; padding: 2mm; text-align: center; }}
  .stat .k {{ font-size: 6.5pt; color: #9fc4d8; text-transform: uppercase; letter-spacing: 0.06em; }}
  .stat .v {{ font-size: 14pt; font-weight: 800; color: white; }}

  .footer {{ display: flex; align-items: center; justify-content: space-between; gap: 5mm; border-top: 0.4mm solid #dbe5ef; padding-top: 3mm; }}
  .footer .id {{ font-size: 8.2pt; color: #4a5d70; line-height: 1.5; }}
  .footer .id b {{ color: #0b1f33; }}
  .qr {{ display: flex; align-items: center; gap: 3mm; }}
  .qr img {{ width: 22mm; height: 22mm; border: 0.3mm solid #dbe5ef; border-radius: 2mm; padding: 0.8mm; background: white; }}
  .qr .txt {{ font-size: 7.2pt; color: #4a5d70; max-width: 52mm; word-break: break-all; }}
  .qr .txt b {{ display: block; color: #0b1f33; font-size: 8pt; margin-bottom: 0.5mm; }}
</style>
</head>
<body>
<div class="poster">
  <div class="header">
    <div class="eyebrow">{INSTITUTION} · {ASSIGNMENT_CODE} · {COURSE}</div>
    <h1>{PROJECT_TITLE}</h1>
    <div class="subtitle">{PROJECT_SUBTITLE}</div>
    <div class="badges">
      <span class="badge">Speech Commands v0.02</span>
      <span class="badge">10 kata</span>
      <span class="badge">DFT / FFT</span>
      <span class="badge">DWT {DWT_WAVELET} level {DWT_LEVEL}</span>
      <span class="badge">Random Forest</span>
      <span class="badge">Streamlit</span>
    </div>
    <div class="author-row">
      <div><b>{STUDENT_NAME}</b> · NRP {STUDENT_NRP}<br>{PROGRAM} · {INSTITUTION}</div>
      <div style="text-align:right">Dosen Pengampu<br><b>{LECTURER_NAME}</b><br>NIP {LECTURER_NIP}</div>
    </div>
  </div>

  <div class="grid">
    <div class="col">
      <div class="card">
        <div class="kicker">Latar Belakang</div>
        <h2>Mengapa DFT dan DWT?</h2>
        <p>Pengenalan kata pendek membutuhkan representasi sinyal yang mampu memisahkan kata-kata
        yang mirip secara akustik. DFT/FFT menangkap distribusi energi frekuensi, sedangkan DWT
        menangkap struktur multiresolusi. Penelitian ini membandingkan keduanya secara terkontrol
        dengan dataset, preprocessing, split, dan klasifier yang sama.</p>
      </div>

      <div class="card">
        <div class="kicker">Dataset & Split</div>
        <h2>{DATASET['n_train'] + DATASET['n_validation'] + DATASET['n_test']:,} klip · 10 kata · speaker-disjoint</h2>
        <p>Speech Commands v0.02: yes, no, up, down, left, right, on, off, stop, go.
        Split resmi validation/testing, dibatasi {DATASET['n_train']:,} train /
        {DATASET['n_validation']:,} validation / {DATASET['n_test']:,} test.</p>
      </div>

      <div class="card">
        <div class="kicker">Metodologi</div>
        <h2>Dua representasi, satu klasifier</h2>
        <div class="two">
          <div class="method">
            <h3>DFT / FFT · {DATASET['n_features_dft']} fitur</h3>
            <p>Log-mel 40 band, 16 segmen temporal, mean/std, serta 7 deskriptor spektral.</p>
          </div>
          <div class="method dwt">
            <h3>DWT · {DATASET['n_features_dwt']} fitur</h3>
            <p>{DWT_WAVELET} level {DWT_LEVEL}: energi subband, 8 statistik, dan energi relatif 8 segmen.</p>
          </div>
        </div>
        <div class="pipeline">
          <div class="step"><div class="num">01</div><div class="name">Audio 16 kHz</div></div>
          <div class="step"><div class="num">02</div><div class="name">Trim & normalisasi</div></div>
          <div class="step"><div class="num">03</div><div class="name">DFT & DWT</div></div>
          <div class="step"><div class="num">04</div><div class="name">Random Forest</div></div>
          <div class="step"><div class="num">05</div><div class="name">Evaluasi</div></div>
          <div class="step"><div class="num">06</div><div class="name">Dashboard</div></div>
        </div>
      </div>

      <div class="card" style="padding:3.5mm 4mm">
        <div class="kicker">Hasil Utama</div>
        <img class="figure" src="{metrics_img}" alt="Perbandingan metrik">
        <div class="figcap">Accuracy dan macro F1 pada test set yang sama.</div>
      </div>

      <div class="card" style="padding:3.5mm 4mm">
        <div class="kicker">Confusion Matrix</div>
        <img class="figure" src="{confusion_img}" alt="Confusion matrix">
        <div class="figcap">Pola kesalahan DFT/FFT, DWT, dan fusion.</div>
      </div>
    </div>

    <div class="col">
      <div class="metric-grid">
        <div class="metric best">
          <div class="label">DFT / FFT</div>
          <div class="value">{dft['accuracy'] * 100:.1f}%</div>
          <div class="note">Macro F1 {dft['macro_f1']:.3f}</div>
        </div>
        <div class="metric">
          <div class="label">DWT</div>
          <div class="value">{dwt['accuracy'] * 100:.1f}%</div>
          <div class="note">Macro F1 {dwt['macro_f1']:.3f}</div>
        </div>
        <div class="metric">
          <div class="label">Fusion</div>
          <div class="value">{fusion['accuracy'] * 100:.1f}%</div>
          <div class="note">Macro F1 {fusion['macro_f1']:.3f}</div>
        </div>
      </div>

      <div class="card" style="padding:3.5mm 4mm">
        <div class="kicker">F1 per Kelas</div>
        <img class="figure" src="{f1_img}" alt="F1 per kelas">
        <div class="figcap">DFT/FFT konsisten unggul di hampir semua kelas.</div>
      </div>

      <div class="card" style="padding:3.5mm 4mm">
        <div class="kicker">Feature Importance</div>
        <img class="figure" src="{importance_img}" alt="Feature importance DFT">
        <div class="figcap">Fitur dominan DFT/FFT (top-20).</div>
      </div>

      <div class="finding">
        <h2>Temuan & Uji McNemar</h2>
        <p><b>{BEST.upper()}</b> memberi performa terbaik dengan akurasi
        <b>{MODELS[BEST]['accuracy'] * 100:.2f}%</b> dan macro F1
        <b>{MODELS[BEST]['macro_f1']:.3f}</b>. Fusion tidak melampaui DFT murni karena
        penambahan dimensi menambah redundansi.</p>
        <div class="stat-row">
          <div class="stat"><div class="k">b</div><div class="v">{MCNEMAR['b']}</div></div>
          <div class="stat"><div class="k">c</div><div class="v">{MCNEMAR['c']}</div></div>
          <div class="stat"><div class="k">χ²</div><div class="v">{MCNEMAR['statistic']:.1f}</div></div>
          <div class="stat"><div class="k">p-value</div><div class="v">&lt;0.001</div></div>
        </div>
      </div>

      <div class="card">
        <div class="kicker">Kesimpulan</div>
        <h2>DFT/FFT unggul signifikan</h2>
        <ul>
          <li>DFT/FFT menangkap detail spektral halus yang penting untuk kata pendek.</li>
          <li>DWT lebih ringkas ({DATASET['n_features_dwt']} vs {DATASET['n_features_dft']} fitur) dan tetap kompetitif.</li>
          <li>Perbedaan DFT vs DWT signifikan pada α = 0,05.</li>
          <li>Prototipe dashboard Streamlit siap diuji secara interaktif.</li>
        </ul>
      </div>

      <div class="card">
        <div class="kicker">Implementasi</div>
        <h2>Dashboard Streamlit</h2>
        <p>Beranda · Prediksi · Perbandingan · Eksperimen · Riwayat · Metodologi.
        Prediksi menampilkan waveform, spektrogram, spektrum DFT, energi subband DWT,
        dan top-3 prediksi.</p>
      </div>
    </div>
  </div>

  <div class="footer">
    <div class="id">
      <b>{STUDENT_NAME}</b> · NRP {STUDENT_NRP} · {PROGRAM}<br>
      {COURSE} · {ASSIGNMENT_CODE} · {INSTITUTION} · 2026<br>
      Kode & laporan: {REPO_URL}
    </div>
    <div class="qr">
      <img src="{qr_uri}" alt="QR aplikasi">
      <div class="txt"><b>Pindai untuk membuka aplikasi</b>{APP_URL}</div>
    </div>
  </div>
</div>
</body>
</html>
"""


async def render(html_path: Path, pdf_path: Path) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1123, "height": 1587})
        await page.goto(html_path.as_uri(), wait_until="networkidle")
        await page.pdf(
            path=str(pdf_path),
            width="297mm",
            height="420mm",
            print_background=True,
            margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
            prefer_css_page_size=True,
        )
        await browser.close()


def main() -> None:
    html = build_html()
    html_path = REPORTS_DIR / "poster.html"
    html_path.write_text(html, encoding="utf-8")
    pdf_path = REPORTS_DIR / "Poster_Tugas_Matematika3_2126640012.pdf"
    asyncio.run(render(html_path, pdf_path))
    png_prefix = REPORTS_DIR / "Poster_Tugas_Matematika3_2126640012"
    subprocess.run(
        ["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf_path), str(png_prefix)],
        check=True,
    )
    print(f"[poster] PDF -> {pdf_path}")
    print(f"[poster] PNG -> {png_prefix}.png")


if __name__ == "__main__":
    main()
