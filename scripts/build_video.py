#!/usr/bin/env python
"""Build the narrated presentation video (MP4 + SRT) with edge-tts and ffmpeg."""
from __future__ import annotations

import asyncio
import base64
import html
import json
import re
import subprocess
import sys
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ASSIGNMENT_CODE,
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
VIDEO_DIR = ASSETS / "video"
BUILD = VIDEO_DIR / "build"
BUILD.mkdir(parents=True, exist_ok=True)
FINAL = REPORTS_DIR / "Video_Tugas_Matematika3_2126640012.mp4"
SRT_FINAL = REPORTS_DIR / "Video_Tugas_Matematika3_2126640012.srt"
VOICE = "id-ID-ArdiNeural"
RATE = "+4%"

METRICS = json.loads((METRICS_DIR / "metrics.json").read_text(encoding="utf-8"))
MODELS = METRICS["models"]
MCNEMAR = METRICS["mcnemar_dft_vs_dwt"]
BEST = max(MODELS, key=lambda key: MODELS[key]["macro_f1"])


def resolve_asset(rel: str) -> Path:
    if rel.startswith("figures/"):
        return FIGURES_DIR / Path(rel).name
    return ASSETS / rel


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def esc(text: str) -> str:
    return html.escape(text)


# ---------------------------------------------------------------------------
# Scene definitions
# ---------------------------------------------------------------------------
SCENES = [
    {
        "key": "01_pembuka",
        "layout": "title",
        "narration": (
            "Assalamualaikum, halo. Saya Prima Aldrin Hasan, NRP 2126640012, mahasiswa D4 Teknik "
            "Elektronika, Politeknik Elektronika Negeri Surabaya. Video ini mempresentasikan tugas "
            "Matematika 3 dengan judul Perbandingan DFT dan DWT pada Pengenalan Kata Pendek, "
            "menggunakan klasifikasi Random Forest."
        ),
    },
    {
        "key": "02_latar",
        "layout": "bullets",
        "kicker": "Latar Belakang",
        "title": "Mengapa DFT dan DWT?",
        "subtitle": "Dua transformasi, satu tugas: mengenali kata dari audio satu detik.",
        "bullets": [
            "Pengenalan kata pendek memetakan klip audio ke salah satu kata yang diketahui.",
            "Kata yang mirip secara akustik, seperti left dan right, menjadi tantangan utama.",
            "DFT menangkap distribusi frekuensi; DWT menangkap struktur multiresolusi.",
            "Keduanya dibandingkan dengan dataset, preprocessing, split, dan klasifier yang sama.",
        ],
        "image": "screenshots/main_03_perbandingan.png",
        "narration": (
            "Pengenalan kata pendek adalah tugas dasar dalam pengolahan sinyal wicara. Kita ingin "
            "memetakan potongan audio berdurasi satu detik ke salah satu kata yang sudah diketahui. "
            "Tantangannya, banyak kata terdengar mirip, misalnya left dan right, atau on dan off. "
            "DFT dan DWT adalah dua transformasi yang sama-sama diajarkan di Matematika 3, tetapi "
            "karakternya berbeda. DFT melihat distribusi frekuensi, sedangkan DWT melihat sinyal "
            "pada beberapa resolusi. Pertanyaannya, mana yang lebih cocok untuk kata pendek? Untuk "
            "menjawabnya, kedua metode dibandingkan dengan dataset, preprocessing, split, dan "
            "klasifier yang sama."
        ),
    },
    {
        "key": "03_dataset",
        "layout": "metrics",
        "kicker": "Dataset",
        "title": "Speech Commands v0.02",
        "subtitle": "Sepuluh kata, ribuan pembicara, split resmi yang speaker-disjoint.",
        "cards": [
            ("31.992", "total klip"),
            ("2.482", "pembicara unik"),
            ("10", "kata target"),
        ],
        "image": "video/dataset_distribution.png",
        "narration": (
            "Dataset yang digunakan adalah Speech Commands versi nol koma nol dua dari Google. Kita "
            "memilih sepuluh kata: yes, no, up, down, left, right, on, off, stop, dan go. Total ada "
            "tiga puluh satu ribu sembilan ratus sembilan puluh dua klip dari dua ribu empat ratus "
            "delapan puluh dua pembicara. Split mengikuti daftar resmi validation dan testing, "
            "sehingga pembicara pada data uji tidak muncul di data latih. Untuk efisiensi, setiap "
            "kelas dibatasi dua ribu lima ratus klip latih, tiga ratus validasi, dan empat ratus uji."
        ),
    },
    {
        "key": "04_preprocessing",
        "layout": "bullets",
        "kicker": "Preprocessing",
        "title": "Menyamakan semua klip",
        "subtitle": "Audio diproses menjadi sinyal mono 16 kHz berdurasi tepat satu detik.",
        "bullets": [
            "Resampling ke 16 kHz dan konversi ke mono.",
            "Pemotongan silence di awal dan akhir.",
            "Normalisasi amplitudo puncak.",
            "Padding atau pemotongan menjadi 16.000 sampel.",
        ],
        "image": "video/preprocessing.png",
        "narration": (
            "Sebelum diekstraksi, setiap audio melewati preprocessing yang sama. Sinyal di-resample "
            "ke enam belas kilohertz dan diubah menjadi mono. Silence di awal dan akhir dipotong, "
            "amplitudo dinormalisasi, lalu sinyal dipad atau dipotong menjadi tepat satu detik. "
            "Konsistensi ini penting karena DFT dan DWT sangat sensitif terhadap durasi dan level "
            "sinyal. Dengan begitu, perbedaan performa benar-benar berasal dari representasi fitur, "
            "bukan dari perbedaan preprocessing."
        ),
    },
    {
        "key": "05_dft",
        "layout": "image-full",
        "kicker": "DFT / FFT",
        "title": "Representasi frekuensi",
        "subtitle": "STFT 25 ms, window Hann, 40 pita mel, dan temporal pooling 16 segmen.",
        "cards": [
            ("734 fitur", "log-mel 16 segmen, mean/std, 7 deskriptor"),
            ("25 ms / 10 ms", "frame length / hop length"),
            ("512 titik", "panjang FFT"),
        ],
        "image": "video/dft_panel.png",
        "narration": (
            "DFT mengubah sinyal waktu menjadi koefisien frekuensi. Implementasi FFT mempercepat "
            "perhitungan dari kuadratik menjadi n log n. Sebelum DFT, sinyal dibingkai dua puluh lima "
            "milidetik dengan hop sepuluh milidetik dan diberi window Hann. Spektrum kemudian "
            "diproyeksikan ke empat puluh pita mel yang meniru persepsi pendengaran, lalu diambil "
            "logaritmanya. Agar informasi waktu tidak hilang, log-mel di-pooling menjadi enam belas "
            "segmen. Ditambah rata-rata dan simpangan baku tiap pita serta tujuh deskriptor spektral, "
            "totalnya ada tujuh ratus tiga puluh empat fitur DFT."
        ),
    },
    {
        "key": "06_dwt",
        "layout": "image-full",
        "kicker": "DWT",
        "title": "Representasi multiresolusi",
        "subtitle": f"Wavelet {DWT_WAVELET} level {DWT_LEVEL}, delapan statistik per subband, dan energi relatif per segmen.",
        "cards": [
            ("112 fitur", "jauh lebih ringkas daripada DFT"),
            ("8 statistik", "energi, entropi, kurtosis, skewness, dan lainnya"),
            ("8 segmen", "energi relatif per subband"),
        ],
        "image": "video/dwt_panel.png",
        "narration": (
            "DWT mendekomposisi sinyal menjadi aproksimasi dan detail pada beberapa level. Setiap "
            "level memakai filter low-pass dan high-pass, lalu downsampling by two. Kita menggunakan "
            "wavelet Daubechies empat dengan level enam. Setiap subband diringkas menjadi delapan "
            "statistik: energi, energi relatif, simpangan baku, rata-rata absolut, nilai maksimum, "
            "entropi, kurtosis, dan skewness. Kita juga menambahkan energi relatif per delapan segmen "
            "waktu untuk menangkap dinamika kata. Total fitur DWT jauh lebih ringkas, yaitu seratus "
            "dua belas fitur."
        ),
    },
    {
        "key": "07_rf",
        "layout": "pipeline",
        "kicker": "Random Forest",
        "title": "Klasifier yang sama untuk perbandingan adil",
        "subtitle": "100 pohon, kedalaman 16, class_weight balanced_subsample, random_state 42.",
        "bullets": [
            "Bootstrap sample dan subset fitur acak membangun setiap pohon.",
            "Prediksi digabungkan melalui majority voting.",
            "Kedalaman dibatasi agar model ringan dan aman untuk dashboard.",
            "Konfigurasi identik untuk DFT, DWT, dan fusion.",
        ],
        "narration": (
            "Kedua representasi dilatih dengan Random Forest yang identik. Random Forest membangun "
            "seratus pohon keputusan pada bootstrap sample dan subset fitur acak, lalu menggabungkan "
            "prediksi melalui majority voting. Kita membatasi kedalaman pohon menjadi enam belas dan "
            "minimal dua sampel per daun agar ukuran model tetap wajar untuk dashboard. Kelas yang "
            "sedikit lebih jarang ditangani dengan balanced subsample. Dengan konfigurasi ini, model "
            "DFT hanya sekitar dua puluh megabita, sehingga aman dijalankan pada hosting dengan "
            "memori terbatas."
        ),
    },
    {
        "key": "08_hasil",
        "layout": "metrics",
        "kicker": "Hasil Utama",
        "title": "DFT/FFT unggul pada test set",
        "subtitle": "Akurasi dan macro F1 dari tiga model pada 3.992 klip uji.",
        "cards": [
            (f"{MODELS['dft']['accuracy'] * 100:.2f}%", "DFT / FFT"),
            (f"{MODELS['dwt']['accuracy'] * 100:.2f}%", "DWT"),
            (f"{MODELS['fusion']['accuracy'] * 100:.2f}%", "Fusion"),
        ],
        "image": "figures/metrics_comparison.png",
        "narration": (
            "Hasil pada test set menunjukkan DFT unggul. DFT mencapai akurasi tujuh puluh delapan "
            "koma dua delapan persen dengan macro F1 nol koma tujuh delapan empat. DWT mencapai enam "
            "puluh sembilan koma enam sembilan persen dengan macro F1 nol koma enam sembilan tujuh. "
            "Fusion DFT dan DWT mencapai tujuh puluh enam koma delapan delapan persen, tetapi tidak "
            "melampaui DFT murni. Artinya, menambah representasi tidak otomatis meningkatkan "
            "performa. Fusion justru menambah dimensi dan redundansi, sehingga pohon keputusan "
            "memiliki lebih banyak pilihan split yang kurang informatif."
        ),
    },
    {
        "key": "09_confusion",
        "layout": "image-full",
        "kicker": "Analisis Kesalahan",
        "title": "Confusion matrix dan F1 per kelas",
        "subtitle": "DFT/FFT konsisten lebih tinggi di hampir semua kelas.",
        "cards": [
            ("yes & stop", "kelas dengan F1 tertinggi"),
            ("no & go", "paling sering tertukar"),
            ("left & right", "selisih DFT vs DWT terbesar"),
        ],
        "image": "figures/confusion_all.png",
        "narration": (
            "Confusion matrix memperlihatkan pola kesalahan yang tidak terlihat dari akurasi agregat. "
            "Pada DFT, kelas yes dan stop sangat baik, sedangkan no dan go lebih sering tertukar. DWT "
            "juga menunjukkan pola serupa, tetapi dengan lebih banyak kesalahan pada kelas left dan "
            "right. Grafik F1 per kelas menegaskan bahwa DFT konsisten lebih tinggi di hampir semua "
            "kelas. Selisih terbesar ada pada kata-kata yang membutuhkan detail spektral halus. Ini "
            "masuk akal karena DFT mempertahankan resolusi frekuensi yang lebih kaya."
        ),
    },
    {
        "key": "10_mcnemar",
        "layout": "two-images",
        "kicker": "Interpretasi & Uji Statistik",
        "title": "Feature importance dan McNemar",
        "subtitle": "Keunggulan DFT bukan kebetulan: p-value jauh di bawah 0,05.",
        "stats": [
            (str(MCNEMAR["b"]), "b"),
            (str(MCNEMAR["c"]), "c"),
            (f"{MCNEMAR['statistic']:.1f}", "chi-square"),
            ("< 0,001", "p-value"),
        ],
        "image_a": "figures/importance_dft.png",
        "image_b": "figures/per_class_f1.png",
        "narration": (
            "Feature importance menunjukkan fitur DFT yang paling berpengaruh berasal dari segmen "
            "awal dan tengah, serta pita mel rendah. Pada DWT, energi subband detail level menengah "
            "dan segmen awal mendominasi. Untuk menguji apakah keunggulan DFT signifikan, kita memakai "
            "uji McNemar. Diperoleh b sama dengan lima ratus tujuh puluh empat, yaitu kasus yang benar "
            "menurut DFT tetapi salah menurut DWT, dan c sama dengan dua ratus tiga puluh satu. Nilai "
            "chi-square seratus empat puluh lima koma tiga dengan p-value jauh di bawah nol koma nol "
            "nol satu. Jadi perbedaannya signifikan pada alpha nol koma nol lima."
        ),
    },
    {
        "key": "11_demo",
        "layout": "demo",
        "narration": (
            "Berikut demonstrasi dashboard. Di halaman Prediksi, kita bisa mengunggah file WAV atau "
            "memilih contoh dari test set. Setelah audio dipilih, aplikasi menampilkan waveform, "
            "spektrogram, spektrum DFT, dan energi subband DWT. Ketiga model dijalankan sekaligus, dan "
            "kita bisa membandingkan prediksi DFT, DWT, serta fusion. Di halaman Perbandingan tersedia "
            "tabel metrik, confusion matrix, F1 per kelas, feature importance, dan hasil uji McNemar. "
            "Dashboard juga menyediakan halaman Eksperimen, Riwayat, dan Metodologi."
        ),
    },
    {
        "key": "12_penutup",
        "layout": "closing",
        "narration": (
            "Kesimpulannya, untuk sepuluh kata pada Speech Commands, DFT atau FFT memberikan performa "
            "terbaik dengan akurasi tujuh puluh delapan koma dua delapan persen. DWT lebih ringkas "
            "dengan seratus dua belas fitur, tetapi akurasinya lebih rendah. Uji McNemar mengonfirmasi "
            "perbedaan tersebut signifikan. Saran pengembangan adalah menambah kosakata, mencoba "
            "wavelet dan level lain, serta menguji audio mikrofon dunia nyata. Terima kasih, semoga "
            "video ini bermanfaat."
        ),
    },
]


# ---------------------------------------------------------------------------
# HTML templates
# ---------------------------------------------------------------------------
CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: 1920px; height: 1080px; }
body {
  font-family: 'Liberation Sans', 'DejaVu Sans', Arial, sans-serif;
  color: #12263a; background: #f8fbfe; overflow: hidden;
}
.frame {
  position: relative; width: 100%; height: 100%; padding: 52px 78px 86px;
  display: flex; flex-direction: column;
  background:
    radial-gradient(circle at 8% 0%, rgba(15,139,141,0.10), transparent 520px),
    radial-gradient(circle at 94% 4%, rgba(233,180,76,0.13), transparent 460px),
    linear-gradient(180deg, #f8fbfe 0%, #ffffff 55%, #f5f9fc 100%);
}
.topbar {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 18px; letter-spacing: 0.14em; text-transform: uppercase;
  color: #6b7c8f; font-weight: 700; border-bottom: 1px solid #dbe5ef; padding-bottom: 13px;
}
.brand { color: #0f6b6d; }
.kicker { margin-top: 28px; color: #0f8b8d; font-size: 20px; font-weight: 800; letter-spacing: 0.18em; text-transform: uppercase; }
h1 { font-size: 58px; line-height: 1.08; letter-spacing: -0.02em; color: #0b1f33; margin: 10px 0 8px; max-width: 1650px; }
.sub { font-size: 25px; color: #5b6b7c; max-width: 1500px; }
.footer {
  margin-top: auto; display: flex; justify-content: space-between; align-items: center;
  font-size: 17px; color: #6b7c8f; border-top: 1px solid #dbe5ef; padding-top: 12px;
}
.footer b { color: #32485d; }
.content { flex: 1; display: grid; grid-template-columns: 1.02fr 0.98fr; gap: 44px; align-items: center; margin-top: 14px; min-height: 0; }
ul { list-style: none; }
li { position: relative; padding-left: 38px; margin-bottom: 20px; font-size: 27px; line-height: 1.45; color: #2b3a4a; }
li:before { content: ""; position: absolute; left: 0; top: 13px; width: 13px; height: 13px; border-radius: 50%; background: #0f8b8d; }
.visual { display: flex; align-items: center; justify-content: center; min-height: 0; }
.visual img { max-width: 100%; max-height: 600px; border-radius: 16px; border: 1px solid #dbe5ef; box-shadow: 0 18px 50px rgba(11,31,51,0.16); }
.content-full { flex: 1; display: flex; flex-direction: column; gap: 18px; margin-top: 12px; min-height: 0; }
.row-cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
.mini { background: #ffffff; border: 1px solid #dbe5ef; border-radius: 14px; padding: 14px 20px; font-size: 21px; color: #5b6b7c; }
.mini b { display: block; color: #0b1f33; font-size: 24px; margin-bottom: 3px; }
.visual-full { flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }
.visual-full img { max-width: 100%; max-height: 100%; border-radius: 14px; border: 1px solid #dbe5ef; box-shadow: 0 16px 44px rgba(11,31,51,0.14); }
.metric-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; margin-top: 24px; }
.big-metric { background: #ffffff; border: 1px solid #dbe5ef; border-radius: 18px; padding: 20px 26px; }
.big-metric .lab { font-size: 19px; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; color: #5b6b7c; }
.big-metric .val { font-size: 62px; font-weight: 800; color: #0f6b6d; line-height: 1.05; margin-top: 4px; }
.big-metric.best { border-color: #0f8b8d; background: #eaf7f5; }
.big-metric.best .val { color: #0b1f33; }
.big-metric .note { font-size: 19px; color: #5b6b7c; margin-top: 3px; }

.title-frame, .closing-frame {
  position: relative; width: 100%; height: 100%; padding: 92px 110px;
  display: flex; flex-direction: column; justify-content: center;
  background: linear-gradient(125deg, #0b1f33 0%, #123c56 55%, #0f6b6d 100%);
  color: #ffffff; overflow: hidden;
}
.title-frame:after, .closing-frame:after {
  content: ""; position: absolute; right: -180px; bottom: -260px;
  width: 820px; height: 820px; border: 2px solid rgba(255,255,255,0.14); border-radius: 50%;
}
.eyebrow { font-size: 21px; letter-spacing: 0.18em; text-transform: uppercase; color: #9fe3df; font-weight: 800; }
h1.title { font-size: 82px; line-height: 1.04; color: #ffffff; margin: 26px 0 20px; max-width: 1560px; }
.title-sub { font-size: 31px; color: #d6e7f2; max-width: 1300px; line-height: 1.35; }
.badges { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 34px; }
.badge { border: 1px solid rgba(255,255,255,0.3); background: rgba(255,255,255,0.09); border-radius: 999px; padding: 9px 20px; font-size: 19px; font-weight: 700; color: #eaf6ff; }
.author { margin-top: 46px; font-size: 23px; color: #d6e7f2; line-height: 1.6; }
.author b { color: #ffffff; font-size: 27px; }
.closing-grid { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 60px; align-items: center; margin-top: 30px; }
.closing-metrics { display: flex; flex-direction: column; gap: 18px; }
.closing-metric { background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18); border-radius: 16px; padding: 18px 24px; }
.closing-metric .k { font-size: 18px; color: #9fc4d8; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 700; }
.closing-metric .v { font-size: 40px; font-weight: 800; color: #ffffff; }
.thanks { font-size: 26px; color: #d6e7f2; line-height: 1.55; }
.thanks b { color: #ffd98a; }

.pipeline-row { display: grid; grid-template-columns: repeat(6, 1fr); gap: 16px; margin: 30px 0 10px; }
.pipe-step { background: #ffffff; border: 1px solid #dbe5ef; border-radius: 16px; padding: 22px 12px; text-align: center; box-shadow: 0 8px 22px rgba(18,38,58,0.05); }
.pipe-step .num { width: 42px; height: 42px; border-radius: 50%; background: #eaf4fb; color: #0f6b6d; font-size: 19px; font-weight: 800; display: flex; align-items: center; justify-content: center; margin: 0 auto 12px; }
.pipe-step .name { font-size: 20px; font-weight: 700; color: #0b1f33; line-height: 1.25; }
.pipeline-body { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 40px; align-items: center; margin-top: 18px; }
.stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 22px; }
.stat-card { background: #0b1f33; color: #ffffff; border-radius: 14px; padding: 16px; text-align: center; }
.stat-card .v { font-size: 38px; font-weight: 800; }
.stat-card .k { font-size: 16px; color: #9fc4d8; text-transform: uppercase; letter-spacing: 0.08em; }
.two-visuals { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; flex: 1; min-height: 0; }
.two-visuals .visual { min-height: 0; }
.two-visuals img { max-width: 100%; max-height: 470px; border-radius: 14px; border: 1px solid #dbe5ef; box-shadow: 0 14px 36px rgba(11,31,51,0.13); }
"""


def shell(body: str, index: int, layout_class: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><style>{CSS}</style></head>
<body class="{layout_class}">
{body}
</body></html>"""


def footer(index: int) -> str:
    # The bottom strip is reserved for burned-in subtitles, so the classic
    # footer is replaced by the compact top bar below.
    return ""


def topbar(index: int) -> str:
    return (
        f'<div class="topbar"><div><b>{STUDENT_NAME}</b> · NRP {STUDENT_NRP}</div>'
        f'<div class="brand">DFT vs DWT · Pengenalan Kata Pendek · {index:02d}</div></div>'
    )


def render_title(scene: dict, index: int) -> str:
    badges = ["Speech Commands v0.02", "10 kata", "DFT / FFT", f"DWT {DWT_WAVELET} level {DWT_LEVEL}", "Random Forest", "Streamlit"]
    badge_html = "".join(f'<span class="badge">{esc(b)}</span>' for b in badges)
    body = f"""
    <div class="title-frame">
      <div class="eyebrow">{INSTITUTION} · {ASSIGNMENT_CODE} · {COURSE}</div>
      <h1 class="title">{PROJECT_TITLE}</h1>
      <div class="title-sub">{PROJECT_SUBTITLE}</div>
      <div class="badges">{badge_html}</div>
      <div class="author"><b>{STUDENT_NAME}</b> · NRP {STUDENT_NRP}<br>
      Dosen Pengampu: {LECTURER_NAME} · NIP {LECTURER_NIP}</div>
    </div>
    """
    return shell(body, index, "title")


def render_bullets(scene: dict, index: int) -> str:
    items = "".join(f"<li>{esc(item)}</li>" for item in scene["bullets"])
    image = data_uri(resolve_asset(scene["image"]))
    body = f"""
    <div class="frame">
      {topbar(index)}
      <div class="kicker">{esc(scene['kicker'])}</div>
      <h1>{esc(scene['title'])}</h1>
      <div class="sub">{esc(scene['subtitle'])}</div>
      <div class="content">
        <ul>{items}</ul>
        <div class="visual"><img src="{image}" alt=""></div>
      </div>
      {footer(index)}
    </div>
    """
    return shell(body, index)


def render_metrics(scene: dict, index: int) -> str:
    cards = ""
    for i, (value, label) in enumerate(scene["cards"]):
        best = " best" if i == 0 and scene["key"] == "08_hasil" else ""
        cards += f'<div class="big-metric{best}"><div class="lab">{esc(label)}</div><div class="val">{esc(value)}</div><div class="note">&nbsp;</div></div>'
    image = data_uri(resolve_asset(scene["image"]))
    body = f"""
    <div class="frame">
      {topbar(index)}
      <div class="kicker">{esc(scene['kicker'])}</div>
      <h1>{esc(scene['title'])}</h1>
      <div class="sub">{esc(scene['subtitle'])}</div>
      <div class="metric-row">{cards}</div>
      <div class="visual-full" style="margin-top:16px;"><img src="{image}" alt=""></div>
      {footer(index)}
    </div>
    """
    return shell(body, index)


def render_image_full(scene: dict, index: int) -> str:
    cards = "".join(
        f'<div class="mini"><b>{esc(a)}</b>{esc(b)}</div>' for a, b in scene["cards"]
    )
    image = data_uri(resolve_asset(scene["image"]))
    body = f"""
    <div class="frame">
      {topbar(index)}
      <div class="kicker">{esc(scene['kicker'])}</div>
      <h1>{esc(scene['title'])}</h1>
      <div class="sub">{esc(scene['subtitle'])}</div>
      <div class="content-full">
        <div class="row-cards">{cards}</div>
        <div class="visual-full"><img src="{image}" alt=""></div>
      </div>
      {footer(index)}
    </div>
    """
    return shell(body, index)


def render_pipeline(scene: dict, index: int) -> str:
    steps = [
        ("01", "Audio 16 kHz"),
        ("02", "Trim & normalisasi"),
        ("03", "DFT & DWT"),
        ("04", "Random Forest"),
        ("05", "Evaluasi"),
        ("06", "Dashboard"),
    ]
    pipeline_html = "".join(
        f'<div class="pipe-step"><div class="num">{num}</div><div class="name">{name}</div></div>'
        for num, name in steps
    )
    items = "".join(f"<li>{esc(item)}</li>" for item in scene["bullets"])
    body = f"""
    <div class="frame">
      {topbar(index)}
      <div class="kicker">{esc(scene['kicker'])}</div>
      <h1>{esc(scene['title'])}</h1>
      <div class="sub">{esc(scene['subtitle'])}</div>
      <div class="pipeline-row">{pipeline_html}</div>
      <div class="pipeline-body">
        <ul>{items}</ul>
        <div class="mini" style="font-size:22px;line-height:1.5;">
          <b style="font-size:26px;">Mengapa Random Forest?</b>
          Tahan terhadap fitur tidak relevan, tidak memerlukan normalisasi ketat,
          mudah diinterpretasikan melalui feature importance, dan cukup ringan untuk
          inferensi real-time pada CPU.
        </div>
      </div>
      {footer(index)}
    </div>
    """
    return shell(body, index)


def render_two_images(scene: dict, index: int) -> str:
    a = data_uri(resolve_asset(scene["image_a"]))
    b = data_uri(resolve_asset(scene["image_b"]))
    stats = "".join(
        f'<div class="stat-card"><div class="v">{esc(v)}</div><div class="k">{esc(k)}</div></div>'
        for v, k in scene["stats"]
    )
    body = f"""
    <div class="frame">
      {topbar(index)}
      <div class="kicker">{esc(scene['kicker'])}</div>
      <h1>{esc(scene['title'])}</h1>
      <div class="sub">{esc(scene['subtitle'])}</div>
      <div class="two-visuals" style="margin-top:14px;">
        <div class="visual"><img src="{a}" alt=""></div>
        <div class="visual"><img src="{b}" alt=""></div>
      </div>
      <div class="stats-row">{stats}</div>
      {footer(index)}
    </div>
    """
    return shell(body, index)


def render_closing(scene: dict, index: int) -> str:
    body = f"""
    <div class="closing-frame">
      <div class="eyebrow">Kesimpulan</div>
      <h1 class="title" style="font-size:66px;max-width:1500px;">DFT/FFT unggul signifikan untuk kata pendek</h1>
      <div class="closing-grid">
        <div class="thanks">
          Untuk sepuluh kata pada Speech Commands, DFT/FFT mencapai akurasi
          <b>{MODELS['dft']['accuracy'] * 100:.2f}%</b> dan macro F1
          <b>{MODELS['dft']['macro_f1']:.3f}</b>. DWT lebih ringkas dengan
          {METRICS['dataset']['n_features_dwt']} fitur, tetapi akurasinya lebih rendah.
          Uji McNemar mengonfirmasi perbedaan tersebut signifikan.<br><br>
          Terima kasih. Semoga video ini bermanfaat.
        </div>
        <div class="closing-metrics">
          <div class="closing-metric"><div class="k">Akurasi DFT / FFT</div><div class="v">{MODELS['dft']['accuracy'] * 100:.2f}%</div></div>
          <div class="closing-metric"><div class="k">Akurasi DWT</div><div class="v">{MODELS['dwt']['accuracy'] * 100:.2f}%</div></div>
          <div class="closing-metric"><div class="k">McNemar p-value</div><div class="v">&lt; 0,001</div></div>
        </div>
      </div>
      <div class="author" style="margin-top:38px;"><b>{STUDENT_NAME}</b> · NRP {STUDENT_NRP} · {PROGRAM} · {INSTITUTION}</div>
    </div>
    """
    return shell(body, index, "closing")


RENDERERS = {
    "title": render_title,
    "bullets": render_bullets,
    "metrics": render_metrics,
    "image-full": render_image_full,
    "pipeline": render_pipeline,
    "two-images": render_two_images,
    "closing": render_closing,
}


# ---------------------------------------------------------------------------
# Build steps
# ---------------------------------------------------------------------------
async def render_slides() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1920, "height": 1080})
        for index, scene in enumerate(SCENES, start=1):
            if scene["layout"] == "demo":
                continue
            html_path = BUILD / f"{scene['key']}.html"
            html_path.write_text(RENDERERS[scene["layout"]](scene, index), encoding="utf-8")
            await page.goto(html_path.as_uri(), wait_until="networkidle")
            await page.wait_for_timeout(350)
            await page.screenshot(path=str(BUILD / f"{scene['key']}.png"))
            print(f"[slide] {scene['key']}")
        await browser.close()


def synthesize() -> dict[str, dict]:
    info = {}
    for scene in SCENES:
        key = scene["key"]
        mp3 = BUILD / f"{key}.mp3"
        srt = BUILD / f"{key}.srt"
        subprocess.run(
            [
                "edge-tts",
                "--voice",
                VOICE,
                "--rate",
                RATE,
                "--text",
                scene["narration"],
                "--write-media",
                str(mp3),
                "--write-subtitles",
                str(srt),
                "--no-progress",
            ],
            check=True,
        )
        duration = float(
            subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp3)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        info[key] = {"audio": mp3, "srt": srt, "duration": duration}
        print(f"[tts] {key}: {duration:.1f}s")
    return info


def demo_trim() -> float:
    meta = VIDEO_DIR / "demo_meta.json"
    if not meta.exists():
        return 0.0
    return float(json.loads(meta.read_text(encoding="utf-8")).get("trim", 0.0))


def segment_duration(scene: dict, info: dict) -> float:
    if scene["layout"] == "demo":
        video = VIDEO_DIR / "demo_raw.webm"
        total = float(
            subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video)],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
        )
        # Keep the demo in sync with the narration; freeze the last frame if needed.
        return info["duration"] + 0.6
    return info["duration"] + 0.55


def make_segment(scene: dict, info: dict, index: int) -> tuple[Path, float]:
    key = scene["key"]
    out = BUILD / f"seg_{index:02d}_{key}.mp4"
    audio = info["audio"]
    duration = segment_duration(scene, info)
    if scene["layout"] == "demo":
        video = VIDEO_DIR / "demo_raw.webm"
        trim = demo_trim()
        filter_complex = (
            "[0:v]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,"
            "fps=30,tpad=stop_mode=clone:stop_duration=60,"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={duration - 0.45:.2f}:d=0.45,format=yuv420p[v];"
            f"[1:a]apad=pad_dur=1,atrim=0:{duration:.3f},"
            f"afade=t=in:st=0:d=0.2,afade=t=out:st={duration - 0.4:.2f}:d=0.4[a]"
        )
        cmd = [
            "ffmpeg", "-y", "-ss", f"{trim:.3f}", "-i", str(video), "-i", str(audio),
            "-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]",
            "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-ar", "48000", "-ac", "2",
            "-b:a", "192k", str(out),
        ]
    else:
        image = BUILD / f"{key}.png"
        filter_complex = (
            f"[0:v]scale=1920:1080,fps=30,"
            f"fade=t=in:st=0:d=0.35,fade=t=out:st={duration - 0.45:.2f}:d=0.45,format=yuv420p[v];"
            f"[1:a]apad=pad_dur=1,atrim=0:{duration:.3f},"
            f"afade=t=in:st=0:d=0.2,afade=t=out:st={duration - 0.4:.2f}:d=0.4[a]"
        )
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-framerate", "30", "-i", str(image), "-i", str(audio),
            "-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]",
            "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-ar", "48000", "-ac", "2",
            "-b:a", "192k", str(out),
        ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"[segment] {out.name} ({duration:.1f}s)")
    return out, duration


def parse_srt(path: Path) -> list[tuple[int, int, str]]:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    blocks = re.split(r"\n\s*\n", text)
    items = []
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3:
            continue
        times = re.match(r"(\d+):(\d+):(\d+),(\d+)\s*-->\s*(\d+):(\d+):(\d+),(\d+)", lines[1])
        if not times:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, times.groups())
        start = ((h1 * 60 + m1) * 60 + s1) * 1000 + ms1
        end = ((h2 * 60 + m2) * 60 + s2) * 1000 + ms2
        items.append((start, end, " ".join(lines[2:]).strip()))
    return items


def format_time(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_caption(text: str, max_len: int = 64) -> list[str]:
    """Split a long caption into readable chunks at word/punctuation boundaries."""
    parts = [part.strip() for part in re.split(r"(?<=[,.;:!?])\s+", text) if part.strip()]
    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current} {part}".strip()
        if len(candidate) <= max_len:
            current = candidate
            continue
        if current:
            chunks.append(current)
        words = part.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) <= max_len:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = word
    if current:
        chunks.append(current)
    return chunks or [text]


def build_srt(info: dict[str, dict], offsets: dict[str, float]) -> list[tuple[int, int, str]]:
    entries = []
    for scene in SCENES:
        key = scene["key"]
        offset = int(offsets[key] * 1000)
        for start, end, text in parse_srt(info[key]["srt"]):
            chunks = split_caption(text)
            total_chars = sum(len(chunk) for chunk in chunks) or 1
            cursor = start + offset
            span = max(end - start, 400)
            for chunk in chunks:
                chunk_ms = span * len(chunk) / total_chars
                entries.append((int(cursor), int(cursor + chunk_ms), chunk))
                cursor += chunk_ms
    entries.sort(key=lambda item: item[0])
    for i in range(len(entries) - 1):
        start, end, text = entries[i]
        next_start = entries[i + 1][0]
        if end > next_start:
            entries[i] = (start, max(start + 200, next_start - 10), text)
    lines = []
    for index, (start, end, text) in enumerate(entries, start=1):
        lines.append(f"{index}\n{format_time(start)} --> {format_time(end)}\n{text}\n")
    SRT_FINAL.write_text("\n".join(lines), encoding="utf-8")
    print(f"[srt] -> {SRT_FINAL}")
    return entries


def ass_time(ms: int) -> str:
    cs = int(round(max(0, ms) / 10))
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Liberation Sans,34,&H00FFFFFF,&H000000FF,&H55331F0B,&H00000000,0,0,0,0,100,100,0,0,3,12,0,2,120,120,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def build_ass(entries: list[tuple[int, int, str]]) -> Path:
    path = REPORTS_DIR / "Video_Tugas_Matematika3_2126640012.ass"
    lines = [ASS_HEADER]
    for start, end, text in entries:
        safe = text.replace("{", "(").replace("}", ")").replace("\n", " ")
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{safe}\n")
    path.write_text("".join(lines), encoding="utf-8")
    print(f"[ass] -> {path}")
    return path


def main() -> None:
    asyncio.run(render_slides())
    info = synthesize()

    segments = []
    offsets = {}
    elapsed = 0.0
    for index, scene in enumerate(SCENES, start=1):
        offsets[scene["key"]] = elapsed
        seg, seg_duration = make_segment(scene, info[scene["key"]], index)
        segments.append(seg)
        elapsed += seg_duration

    concat_file = BUILD / "concat.txt"
    concat_file.write_text("".join(f"file '{seg.as_posix()}'\n" for seg in segments), encoding="utf-8")
    joined = BUILD / "video_joined.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", str(joined)],
        check=True,
        capture_output=True,
    )
    entries = build_srt(info, offsets)

    # Burn subtitles for a self-contained deliverable.
    ass_path = build_ass(entries)
    subtitle_filter = f"ass={ass_path.as_posix()}"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(joined),
            "-vf", subtitle_filter,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-c:a", "copy", str(FINAL),
        ],
        check=True,
        capture_output=True,
    )
    duration = float(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(FINAL)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    size_mb = FINAL.stat().st_size / (1024 * 1024)
    print(f"[video] {FINAL} · {duration / 60:.1f} min · {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
