#!/usr/bin/env python
"""Build the final Indonesian report (DOCX) from experiment artifacts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ARTIFACTS,
    ASSIGNMENT_CODE,
    CLASSES,
    COURSE,
    DATA_PROCESSED,
    DWT_LEVEL,
    DWT_WAVELET,
    FIGURES_DIR,
    FRAME_LENGTH,
    HOP_LENGTH,
    INSTITUTION,
    LECTURER_NAME,
    LECTURER_NIP,
    METRICS_DIR,
    N_FFT,
    N_MELS,
    PROGRAM,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    REPORTS_DIR,
    SAMPLE_RATE,
    STUDENT_NAME,
    STUDENT_NRP,
)

OUT = REPORTS_DIR / "Laporan_Tugas_Matematika3_2126640012.docx"
SCREENSHOTS = ROOT / "assets" / "screenshots"
FORMULA_DIR = ARTIFACTS / "formulas"
FORMULA_DIR.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x0B, 0x1F, 0x33)
TEAL = RGBColor(0x0F, 0x6B, 0x6D)
GREY = RGBColor(0x5B, 0x6B, 0x7C)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


METRICS = load_json(METRICS_DIR / "metrics.json")
FEATURE_META = load_json(DATA_PROCESSED / "feature_meta.json")
EXPERIMENTS = pd.read_csv(METRICS_DIR / "experiments.csv")
MANIFEST = pd.read_csv(DATA_PROCESSED / "manifest.csv")

MODELS = METRICS["models"]
DATASET = METRICS["dataset"]
MCNEMAR = METRICS["mcnemar_dft_vs_dwt"]
BEST = max(MODELS, key=lambda key: MODELS[key]["macro_f1"])


# ---------------------------------------------------------------------------
# Document helpers
# ---------------------------------------------------------------------------
def set_cell_shading(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)


def style_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.28
    normal.paragraph_format.space_after = Pt(5)

    for name, size in [("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11.5)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = NAVY
        style.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True


def setup_page(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.4)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.8)
        section.right_margin = Cm(2.4)


def para(
    doc: Document,
    text: str = "",
    *,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    bold: bool = False,
    italic: bool = False,
    size: float | None = None,
    color: RGBColor | None = None,
    space_after: float | None = None,
    first_indent: float | None = None,
):
    p = doc.add_paragraph()
    p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_indent)
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = color
    return p


def bullets(doc: Document, items: list[str], style: str = "List Bullet") -> None:
    for item in items:
        p = doc.add_paragraph(item, style=style)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def numbered(doc: Document, items: list[str]) -> None:
    for index, item in enumerate(items, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(f"{index}.  ").bold = True
        p.add_run(item)


def table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float] | None = None,
          font_size: float = 9.5) -> None:
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, header in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(header)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(hdr[i], "123C56")
    set_repeat_table_header(tbl.rows[0])
    for row in rows:
        cells = tbl.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(value))
            run.font.size = Pt(font_size)
    if widths:
        for i, width in enumerate(widths):
            for row in tbl.rows:
                row.cells[i].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def caption(doc: Document, text: str, kind: str = "Gambar") -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run(f"{kind} 1. " if False else text)
    run.italic = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = GREY


def figure(doc: Document, path: Path, caption_text: str, width_cm: float = 14.5) -> None:
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, caption_text)


def formula(doc: Document, latex: str, name: str, width_cm: float = 11.0) -> None:
    path = FORMULA_DIR / f"{name}.png"
    fig = plt.figure(figsize=(7.2, 1.05))
    fig.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=17, color="#12263a")
    fig.savefig(path, dpi=320, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.add_run().add_picture(str(path), width=Cm(width_cm))


def page_break(doc: Document) -> None:
    doc.add_page_break()


def chapter(doc: Document, title: str) -> None:
    h = doc.add_heading(title, level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h.paragraph_format.page_break_before = True


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------
def build_cover(doc: Document) -> None:
    for _ in range(2):
        doc.add_paragraph()
    para(doc, "TUGAS MATA KULIAH " + COURSE.upper(), align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=12, color=GREY)
    para(doc, ASSIGNMENT_CODE, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=11, color=TEAL)
    doc.add_paragraph()
    para(doc, PROJECT_TITLE.upper(), align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=21, color=NAVY)
    para(doc, PROJECT_SUBTITLE, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=12, color=GREY)
    doc.add_paragraph()
    doc.add_paragraph()

    # Decorative metric strip
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    values = [
        ("DFT / FFT", f"{MODELS['dft']['accuracy'] * 100:.1f}%"),
        ("DWT", f"{MODELS['dwt']['accuracy'] * 100:.1f}%"),
        ("FUSION", f"{MODELS['fusion']['accuracy'] * 100:.1f}%"),
    ]
    for cell, (label, value) in zip(tbl.rows[0].cells, values):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p.add_run(label + "\n")
        r1.font.size = Pt(8.5)
        r1.bold = True
        r1.font.color.rgb = GREY
        r2 = p.add_run(value)
        r2.font.size = Pt(22)
        r2.bold = True
        r2.font.color.rgb = TEAL
        set_cell_shading(cell, "F1F7FA")

    for _ in range(3):
        doc.add_paragraph()
    para(doc, "Disusun oleh:", align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
    para(doc, STUDENT_NAME, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=13, color=NAVY)
    para(doc, f"NRP {STUDENT_NRP}", align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
    doc.add_paragraph()
    para(doc, "Dosen Pengampu:", align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
    para(doc, LECTURER_NAME, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=12)
    para(doc, f"NIP {LECTURER_NIP}", align=WD_ALIGN_PARAGRAPH.CENTER, size=10, color=GREY)
    for _ in range(2):
        doc.add_paragraph()
    para(doc, f"PROGRAM STUDI {PROGRAM.upper()}", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=11)
    para(doc, "DEPARTEMEN TEKNIK ELEKTRO", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=11)
    para(doc, INSTITUTION.upper(), align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=11)
    para(doc, "2026", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=11)


def build_abstract(doc: Document) -> None:
    h = doc.add_heading("ABSTRAK", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h.paragraph_format.page_break_before = True
    para(
        doc,
        "Penelitian ini membandingkan Discrete Fourier Transform (DFT/FFT) dan Discrete Wavelet "
        "Transform (DWT) sebagai metode ekstraksi fitur pada pengenalan kata pendek berbahasa "
        "Inggris. Sepuluh kata dari dataset Speech Commands v0.02 digunakan, yaitu yes, no, up, "
        "down, left, right, on, off, stop, dan go. Setiap klip dipreproses menjadi sinyal mono "
        "16 kHz berdurasi satu detik, lalu direpresentasikan dengan dua keluarga fitur yang "
        "berbeda: DFT/FFT berbasis log-mel band energy dengan temporal pooling, serta DWT "
        "wavelet db4 level enam yang diperkaya energi relatif per segmen. Klasifikasi dilakukan "
        "dengan Random Forest yang sama agar perbandingan adil. Hasil pada test set menunjukkan "
        f"DFT/FFT mencapai akurasi {MODELS['dft']['accuracy'] * 100:.2f}% dan macro F1 "
        f"{MODELS['dft']['macro_f1']:.3f}, sedangkan DWT mencapai akurasi "
        f"{MODELS['dwt']['accuracy'] * 100:.2f}% dan macro F1 {MODELS['dwt']['macro_f1']:.3f}. "
        f"Fusion fitur DFT+DWT menghasilkan akurasi {MODELS['fusion']['accuracy'] * 100:.2f}%. "
        f"Uji McNemar memberikan chi-square = {MCNEMAR['statistic']:.2f} dan p < 0,001, sehingga "
        "perbedaan DFT dan DWT signifikan secara statistik pada alpha 0,05. DFT/FFT unggul karena "
        "menangkap detail spektral halus, sementara DWT lebih ringkas. Sistem diimplementasikan "
        "sebagai dashboard Streamlit interaktif yang menyediakan prediksi, perbandingan model, "
        "eksperimen, riwayat, dan penjelasan metodologi.",
        first_indent=0.8,
    )
    para(doc, "Kata kunci: DFT, FFT, DWT, Random Forest, Speech Commands, pengenalan kata pendek.",
         italic=True, size=10.5)
    doc.add_paragraph()
    para(doc, "ABSTRACT", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=13, color=NAVY)
    para(
        doc,
        "This study compares the Discrete Fourier Transform (DFT/FFT) and the Discrete Wavelet "
        "Transform (DWT) as feature extractors for short-word recognition. Ten words from the "
        "Speech Commands v0.02 dataset are used: yes, no, up, down, left, right, on, off, stop, "
        "and go. Each clip is preprocessed into a one-second mono 16 kHz signal and represented "
        "by two different feature families: DFT/FFT log-mel band energies with temporal pooling, "
        "and six-level db4 DWT features enriched with segment-wise relative energies. The same "
        "Random Forest classifier is used for a fair comparison. On the test set, DFT/FFT achieves "
        f"{MODELS['dft']['accuracy'] * 100:.2f}% accuracy and {MODELS['dft']['macro_f1']:.3f} macro F1, "
        f"while DWT achieves {MODELS['dwt']['accuracy'] * 100:.2f}% accuracy and "
        f"{MODELS['dwt']['macro_f1']:.3f} macro F1. A McNemar test yields chi-square = "
        f"{MCNEMAR['statistic']:.2f} and p < 0.001, indicating a statistically significant "
        "difference at alpha 0.05. The system is delivered as an interactive Streamlit dashboard.",
        first_indent=0.8,
    )
    para(doc, "Keywords: DFT, FFT, DWT, Random Forest, Speech Commands, short-word recognition.",
         italic=True, size=10.5)


def build_chapter1(doc: Document) -> None:
    chapter(doc, "BAB I  PENDAHULUAN")
    doc.add_heading("1.1  Latar Belakang", level=2)
    para(
        doc,
        "Pengenalan kata pendek (short-word recognition) merupakan salah satu permasalahan dasar "
        "dalam pengolahan sinyal wicara. Tujuannya adalah memetakan potongan audio berdurasi singkat "
        "ke salah satu kata yang telah diketahui. Masalah ini relevan untuk antarmuka suara sederhana, "
        "kontrol perangkat, dan sebagai batu loncatan sebelum membangun sistem pengenalan wicara yang "
        "lebih kompleks. Tantangan utamanya bukan sekadar membedakan pola amplitudo, tetapi menemukan "
        "representasi yang mampu memisahkan kata-kata yang mirip secara akustik.",
        first_indent=0.8,
    )
    para(
        doc,
        "Dua pendekatan transformasi yang sering diajarkan pada mata kuliah Matematika 3 adalah "
        "Discrete Fourier Transform (DFT) dan Discrete Wavelet Transform (DWT). DFT menguraikan sinyal "
        "menjadi komponen frekuensi sinusoidal, sehingga sangat efektif untuk melihat distribusi energi "
        "pada tiap pita frekuensi. DWT menguraikan sinyal pada beberapa resolusi melalui filter low-pass "
        "dan high-pass, sehingga mampu menangkap perubahan cepat sekaligus struktur kasar sinyal. Kedua "
        "transformasi memiliki karakter yang berbeda, tetapi belum tentu salah satunya selalu lebih baik "
        "untuk semua tugas.",
        first_indent=0.8,
    )
    para(
        doc,
        "Pada tugas ini, kedua transformasi dibandingkan secara terkontrol menggunakan dataset yang sama, "
        "preprocessing yang sama, split data yang sama, dan klasifier Random Forest yang sama. Dengan "
        "demikian, perbedaan performa dapat diatribusikan terutama pada desain fitur, bukan pada faktor "
        "lain. Selain membandingkan, proyek ini juga membangun prototipe aplikasi dashboard agar hasil "
        "eksperimen dapat diuji secara interaktif.",
        first_indent=0.8,
    )

    doc.add_heading("1.2  Rumusan Masalah", level=2)
    numbered(
        doc,
        [
            "Bagaimana merancang fitur DFT/FFT dan DWT yang sesuai untuk pengenalan sepuluh kata pendek?",
            "Seberapa besar perbedaan akurasi dan macro F1 antara fitur DFT/FFT dan DWT dengan Random Forest?",
            "Apakah perbedaan performa tersebut signifikan secara statistik?",
            "Bagaimana mengimplementasikan hasil eksperimen menjadi dashboard yang dapat digunakan?",
        ],
    )

    doc.add_heading("1.3  Tujuan", level=2)
    numbered(
        doc,
        [
            "Membangun pipeline ekstraksi fitur DFT/FFT dan DWT untuk sinyal wicara satu detik.",
            "Membandingkan performa kedua representasi menggunakan Random Forest pada test set yang sama.",
            "Menguji signifikansi perbedaan performa dengan uji McNemar.",
            "Menyediakan dashboard Streamlit dan dokumentasi yang reproducible.",
        ],
    )

    doc.add_heading("1.4  Manfaat", level=2)
    para(
        doc,
        "Secara akademik, penelitian ini memberikan gambaran konkret mengenai trade-off antara "
        "representasi frekuensi global (DFT) dan representasi multiresolusi (DWT) pada tugas "
        "klasifikasi audio. Secara praktis, hasilnya dapat menjadi acuan awal dalam memilih fitur "
        "untuk prototipe kontrol suara dengan sumber daya komputasi terbatas.",
        first_indent=0.8,
    )

    doc.add_heading("1.5  Batasan Masalah", level=2)
    bullets(
        doc,
        [
            "Dataset dibatasi pada sepuluh kata dari Speech Commands v0.02, bukan kosakata terbuka.",
            "Setiap klip dipotong atau dipad menjadi satu detik pada 16 kHz mono.",
            "Klasifier dibatasi pada Random Forest dengan konfigurasi yang dilaporkan pada Bab III.",
            "Split train/validation/test mengikuti daftar resmi dataset, dengan pembatasan jumlah klip per kelas untuk efisiensi.",
            "Aplikasi merupakan prototipe akademik dan belum dimaksudkan sebagai produk komersial.",
        ],
    )


def build_chapter2(doc: Document) -> None:
    chapter(doc, "BAB II  TINJAUAN PUSTAKA")
    doc.add_heading("2.1  Pengenalan Kata Pendek", level=2)
    para(
        doc,
        "Pengenalan kata pendek adalah tugas klasifikasi audio di mana masukan berupa klip singkat "
        "dan keluaran berupa salah satu label dari kosakata terbatas. Karena durasi klip pendek, "
        "informasi yang tersedia terbatas pada beberapa fonem. Kata-kata yang berbeda satu fonem, "
        "seperti left dan right atau on dan off, menjadi kasus yang menantang. Oleh karena itu, "
        "kualitas representasi fitur memegang peranan penting.",
        first_indent=0.8,
    )

    doc.add_heading("2.2  Dataset Speech Commands", level=2)
    para(
        doc,
        "Speech Commands v0.02 diperkenalkan oleh Warden (2018) sebagai dataset untuk pengenalan "
        "kata terbatas. Dataset berisi puluhan ribu klip satu detik yang direkam oleh ribuan pembicara "
        "berbeda. Dataset menyediakan daftar validation dan testing resmi yang disusun berdasarkan "
        "pembicara, sehingga klip dari pembicara yang sama tidak muncul di dua split berbeda. Sifat "
        "speaker-disjoint ini penting agar evaluasi tidak terlalu optimistis.",
        first_indent=0.8,
    )

    doc.add_heading("2.3  Discrete Fourier Transform (DFT)", level=2)
    para(
        doc,
        "DFT mengubah sinyal diskrit x[n] berpanjang N menjadi koefisien frekuensi X[k]. "
        "Implementasi Fast Fourier Transform (FFT) menurunkan kompleksitas dari O(N^2) menjadi "
        "O(N log N), sehingga DFT menjadi praktis untuk analisis frame pendek.",
        first_indent=0.8,
    )
    formula(doc, r"X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-j 2\pi k n / N},\quad k=0,1,\ldots,N-1", "dft")
    para(
        doc,
        "Sebelum DFT, sinyal dibingkai dengan window Hann untuk mengurangi kebocoran spektral "
        "(spectral leakage) akibat pemotongan sinyal.",
        first_indent=0.8,
    )
    formula(doc, r"w[n] = 0.5\left(1-\cos\frac{2\pi n}{N-1}\right)", "hann")
    para(
        doc,
        "Pada implementasi, DFT tidak dipakai mentah-mentah sebagai vektor panjang. Spektrum "
        "diproyeksikan ke skala mel yang meniru persepsi pendengaran manusia, lalu diambil "
        "logaritmanya. Untuk mempertahankan informasi temporal, log-mel band energy di-pooling "
        "menjadi sejumlah segmen waktu tetap. Pendekatan ini terbukti jauh lebih baik daripada "
        "hanya mengambil rata-rata seluruh waktu.",
        first_indent=0.8,
    )

    doc.add_heading("2.4  Discrete Wavelet Transform (DWT)", level=2)
    para(
        doc,
        "DWT mendekomposisi sinyal menjadi aproksimasi dan detail pada beberapa level. Setiap level "
        "menerapkan filter low-pass h[k] dan high-pass g[k], lalu melakukan downsampling by two. "
        "Hasilnya adalah representasi multiresolusi yang memusatkan energi pada skala yang berbeda.",
        first_indent=0.8,
    )
    formula(
        doc,
        r"cA_j[n] = \sum_k h[k]\, cA_{j-1}[2n-k],\quad cD_j[n] = \sum_k g[k]\, cA_{j-1}[2n-k]",
        "dwt",
        width_cm=14.0,
    )
    para(
        doc,
        "Energi setiap subband dihitung dari koefisien wavelet. Energi relatif memberikan gambaran "
        "proporsi energi pada skala tertentu, sehingga fitur menjadi lebih tahan terhadap perbedaan "
        "volume rekaman.",
        first_indent=0.8,
    )
    formula(doc, r"E_j = \sum_n |c_j[n]|^2,\qquad \tilde{E}_j = \frac{E_j}{\sum_m E_m}", "energy")
    para(
        doc,
        "Pada penelitian ini digunakan wavelet Daubechies 4 (db4) dengan level dekomposisi enam. "
        "Selain statistik global tiap subband, ditambahkan energi relatif per delapan segmen waktu "
        "untuk menangkap dinamika temporal kata.",
        first_indent=0.8,
    )

    doc.add_heading("2.5  Random Forest", level=2)
    para(
        doc,
        "Random Forest adalah ensemble decision tree yang dilatih pada bootstrap sample dan subset "
        "fitur acak. Setiap pohon menghasilkan prediksi, lalu kelas akhir ditentukan melalui majority "
        "voting. Randomisasi pada data dan fitur menurunkan korelasi antar-pohon sehingga variansi "
        "model berkurang.",
        first_indent=0.8,
    )
    formula(doc, r"\hat{y} = \mathrm{mode}\left\{h_t(\mathbf{x})\right\}_{t=1}^{T}", "rf")
    para(
        doc,
        "Random Forest dipilih karena relatif tahan terhadap fitur yang tidak relevan, tidak "
        "memerlukan normalisasi ketat, dan mudah diinterpretasikan melalui feature importance. "
        "Namun, model ini menyimpan banyak pohon sehingga ukuran model perlu diperhatikan saat "
        "dideploy ke lingkungan dengan memori terbatas.",
        first_indent=0.8,
    )

    doc.add_heading("2.6  Metrik Evaluasi dan Uji McNemar", level=2)
    para(
        doc,
        "Akurasi mengukur proporsi prediksi yang benar, sedangkan macro F1 merata-ratakan F1 setiap "
        "kelas sehingga kelas yang lebih sulit tetap diperhitungkan.",
        first_indent=0.8,
    )
    formula(doc, r"\mathrm{Accuracy} = \frac{TP+TN}{TP+TN+FP+FN}", "accuracy", width_cm=8.5)
    formula(
        doc,
        r"F1 = 2\cdot\frac{\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}",
        "f1",
        width_cm=9.5,
    )
    para(
        doc,
        "Untuk membandingkan dua model pada test set yang sama, digunakan uji McNemar. Misalkan b "
        "adalah jumlah sampel yang benar menurut DFT tetapi salah menurut DWT, dan c adalah jumlah "
        "sampel yang benar menurut DWT tetapi salah menurut DFT.",
        first_indent=0.8,
    )
    formula(doc, r"\chi^2 = \frac{(|b-c|-1)^2}{b+c}", "mcnemar", width_cm=7.0)
    para(
        doc,
        "Nilai chi-square dibandingkan dengan distribusi chi-square derajat kebebasan satu. Jika "
        "p-value < 0,05, perbedaan performa dianggap signifikan secara statistik.",
        first_indent=0.8,
    )


def build_chapter3(doc: Document) -> None:
    chapter(doc, "BAB III  METODOLOGI")
    doc.add_heading("3.1  Alur Penelitian", level=2)
    para(
        doc,
        "Penelitian dilakukan dalam lima tahap: (1) penyiapan dataset dan split, (2) preprocessing "
        "audio, (3) ekstraksi fitur DFT/FFT dan DWT, (4) pelatihan serta evaluasi Random Forest, dan "
        "(5) implementasi dashboard. Seluruh tahap ditulis sebagai skrip Python agar dapat direproduksi.",
        first_indent=0.8,
    )

    doc.add_heading("3.2  Dataset dan Pembagian Data", level=2)
    counts = MANIFEST.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    rows = []
    for split in ["train", "validation", "test"]:
        if split in counts.index:
            rows.append([split, *[str(int(counts.loc[split, c])) for c in CLASSES], str(int(counts.loc[split].sum()))])
    rows.append(["Total", *[str(int(counts[c].sum())) for c in CLASSES], str(int(counts.values.sum()))])
    table(
        doc,
        ["Split", *CLASSES, "Total"],
        rows,
        widths=[2.0] + [1.25] * 10 + [1.4],
        font_size=7.5,
    )
    caption(doc, "Tabel 3.1  Jumlah klip per kelas dan split setelah pembatasan per kelas.", "Tabel")
    para(
        doc,
        f"Total klip yang dipakai adalah {len(MANIFEST):,} dengan {MANIFEST['speaker'].nunique():,} "
        "pembicara unik. Split mengikuti validation_list.txt dan testing_list.txt resmi. Untuk "
        "mengendalikan waktu komputasi, jumlah klip per kelas dibatasi pada 2.500 untuk train, 300 "
        "untuk validation, dan 400 untuk test. Pembatasan dilakukan setelah split resmi ditentukan, "
        "sehingga tidak ada kebocoran pembicara antar-split.",
        first_indent=0.8,
    )

    doc.add_heading("3.3  Preprocessing Audio", level=2)
    bullets(
        doc,
        [
            f"Resampling ke {SAMPLE_RATE} Hz dan konversi ke mono.",
            "Pemotongan silence di awal dan akhir dengan ambang relatif terhadap amplitudo maksimum.",
            "Normalisasi amplitudo puncak.",
            f"Padding atau pemotongan menjadi tepat {int(SAMPLE_RATE * 1.0)} sampel (1 detik).",
        ],
    )
    para(
        doc,
        "Preprocessing yang konsisten penting karena fitur DFT dan DWT sangat sensitif terhadap "
        "perbedaan durasi dan level sinyal. Dengan menyamakan durasi, jumlah frame dan koefisien "
        "menjadi seragam sehingga fitur dapat dibandingkan secara langsung.",
        first_indent=0.8,
    )

    doc.add_heading("3.4  Ekstraksi Fitur DFT/FFT", level=2)
    para(
        doc,
        f"DFT dihitung pada frame {FRAME_LENGTH} sampel (25 ms) dengan hop {HOP_LENGTH} sampel "
        f"(10 ms) dan panjang FFT {N_FFT}. Dari spektrum dihasilkan {N_MELS} mel band. Setiap klip "
        f"menghasilkan {FEATURE_META['dft']['n_features']} fitur:",
        first_indent=0.8,
    )
    bullets(
        doc,
        [
            "Log-mel band energy yang di-pooling menjadi 16 segmen waktu (16 x 40 = 640 fitur).",
            "Rata-rata dan simpangan baku tiap mel band (80 fitur).",
            "Rata-rata dan simpangan baku spectral centroid, bandwidth, rolloff, flatness, flux, RMS, dan zero-crossing rate (14 fitur).",
        ],
    )

    doc.add_heading("3.5  Ekstraksi Fitur DWT", level=2)
    para(
        doc,
        f"DWT menggunakan wavelet {DWT_WAVELET} level {DWT_LEVEL}. Setiap subband diringkas menjadi "
        f"delapan statistik: energi, energi relatif, simpangan baku, rata-rata absolut, nilai absolut "
        f"maksimum, entropi, kurtosis, dan skewness. Ditambahkan energi relatif per delapan segmen "
        f"waktu untuk setiap subband. Total fitur DWT adalah {FEATURE_META['dwt']['n_features']}.",
        first_indent=0.8,
    )

    doc.add_heading("3.6  Fusion Fitur", level=2)
    para(
        doc,
        f"Sebagai pembanding tambahan, fitur DFT dan DWT digabungkan secara vertikal menjadi "
        f"{DATASET['n_features_dft'] + DATASET['n_features_dwt']} fitur. Fusion tidak menjadi fokus "
        "utama, tetapi membantu melihat apakah penggabungan dua representasi memberikan nilai tambah.",
        first_indent=0.8,
    )

    doc.add_heading("3.7  Pelatihan dan Hyperparameter", level=2)
    params = MODELS["dft"]["params"]
    table(
        doc,
        ["Parameter", "Nilai"],
        [
            ["n_estimators", str(params["n_estimators"])],
            ["max_depth", str(params["max_depth"])],
            ["min_samples_leaf", str(params["min_samples_leaf"])],
            ["max_features", str(params["max_features"])],
            ["class_weight", str(params["class_weight"])],
            ["random_state", str(params["random_state"])],
            ["n_jobs", "-1 (semua core)"],
        ],
        widths=[6.0, 6.0],
    )
    caption(doc, "Tabel 3.2  Hyperparameter Random Forest.", "Tabel")
    para(
        doc,
        "Kedua model memakai konfigurasi yang identik. Pembatasan max_depth dan min_samples_leaf "
        "dipilih agar ukuran model tetap wajar untuk deployment, tanpa menurunkan akurasi secara "
        "berarti. Data latih tidak di-oversample; ketidakseimbangan ringan ditangani melalui "
        "class_weight='balanced_subsample'.",
        first_indent=0.8,
    )

    doc.add_heading("3.8  Evaluasi", level=2)
    para(
        doc,
        "Evaluasi dilakukan pada test set yang tidak dipakai saat pelatihan maupun pemilihan model. "
        "Metrik yang dilaporkan meliputi accuracy, macro precision, macro recall, macro F1, weighted "
        "F1, confusion matrix, dan F1 per kelas. Perbandingan DFT dan DWT menggunakan uji McNemar. "
        "Selain itu diukur latency inferensi per klip dan waktu pelatihan.",
        first_indent=0.8,
    )

    doc.add_heading("3.9  Perancangan Dashboard", level=2)
    para(
        doc,
        "Dashboard dibangun dengan Streamlit dan terdiri atas enam halaman: Beranda, Prediksi, "
        "Perbandingan, Eksperimen, Riwayat, dan Metodologi. Halaman Prediksi menerima unggahan WAV "
        "atau contoh dari test set, menampilkan waveform, spektrogram, spektrum DFT, energi subband "
        "DWT, serta top-3 prediksi dari ketiga model. Halaman Perbandingan menampilkan tabel metrik, "
        "confusion matrix, F1 per kelas, feature importance, dan hasil uji McNemar.",
        first_indent=0.8,
    )


def build_confusion_overview() -> Path:
    path = FIGURES_DIR / "confusion_all.png"
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, name in zip(axes, ["dft", "dwt", "fusion"]):
        cm = np.asarray(MODELS[name]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            ax=ax,
            annot_kws={"size": 7},
            linewidths=0.4,
            linecolor="white",
        )
        ax.set_title(name.upper(), fontsize=12, fontweight="bold")
        ax.set_xlabel("Prediksi", fontsize=9)
        ax.set_ylabel("Aktual", fontsize=9)
        ax.tick_params(labelsize=7.5)
    fig.suptitle("Confusion Matrix pada Test Set", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def build_chapter4(doc: Document) -> None:
    chapter(doc, "BAB IV  HASIL DAN PEMBAHASAN")
    doc.add_heading("4.1  Ringkasan Hasil", level=2)
    para(
        doc,
        "Tabel 4.1 merangkum performa ketiga model pada test set. DFT/FFT memperoleh akurasi "
        f"{MODELS['dft']['accuracy'] * 100:.2f}% dan macro F1 {MODELS['dft']['macro_f1']:.3f}, "
        f"diikuti fusion {MODELS['fusion']['accuracy'] * 100:.2f}% dan DWT "
        f"{MODELS['dwt']['accuracy'] * 100:.2f}%.",
        first_indent=0.8,
    )
    rows = []
    for name in ["dft", "dwt", "fusion"]:
        m = MODELS[name]
        rows.append(
            [
                name.upper(),
                f"{m['accuracy']:.4f}",
                f"{m['macro_f1']:.4f}",
                f"{m['weighted_f1']:.4f}",
                f"{m['macro_precision']:.4f}",
                f"{m['macro_recall']:.4f}",
                f"{m['val_accuracy']:.4f}",
                str(m["n_features"]),
                f"{m['latency_ms_per_clip']:.3f}",
            ]
        )
    table(
        doc,
        ["Model", "Accuracy", "Macro F1", "Weighted F1", "Macro P", "Macro R", "Val Acc", "Fitur", "Latency (ms)"],
        rows,
        widths=[1.9, 1.8, 1.8, 1.9, 1.7, 1.7, 1.7, 1.3, 1.9],
        font_size=8.5,
    )
    caption(doc, "Tabel 4.1  Perbandingan metrik pada test set.", "Tabel")
    figure(doc, FIGURES_DIR / "metrics_comparison.png", "Gambar 4.1  Perbandingan accuracy dan macro F1 antar-model.", 13.0)

    doc.add_heading("4.2  Confusion Matrix", level=2)
    para(
        doc,
        "Confusion matrix memperlihatkan pola kesalahan yang tidak terlihat dari akurasi agregat. "
        "Pada model DFT, kelas yes dan stop memiliki performa tinggi, sedangkan no dan go lebih "
        "sering tertukar dengan kelas lain. Kata-kata pendek dengan pola spektral mirip memang lebih "
        "sulit dipisahkan.",
        first_indent=0.8,
    )
    figure(doc, build_confusion_overview(), "Gambar 4.2  Confusion matrix DFT/FFT, DWT, dan fusion pada test set.", 16.0)

    doc.add_heading("4.3  F1 per Kelas", level=2)
    para(
        doc,
        "Gambar 4.3 menunjukkan F1 setiap kelas untuk ketiga model. DFT/FFT konsisten lebih tinggi "
        "pada hampir semua kelas. Selisih terbesar terlihat pada kelas left dan right, yang "
        "menunjukkan bahwa detail spektral halus membantu membedakan kata-kata dengan pola temporal "
        "mirip. DWT masih kompetitif pada kelas stop dan yes yang energinya terkonsentrasi pada "
        "subband tertentu.",
        first_indent=0.8,
    )
    figure(doc, FIGURES_DIR / "per_class_f1.png", "Gambar 4.3  F1 per kelas untuk DFT, DWT, dan fusion.", 14.0)

    doc.add_heading("4.4  Feature Importance", level=2)
    para(
        doc,
        "Feature importance Random Forest menunjukkan fitur yang paling sering menurunkan impurity. "
        "Pada DFT, fitur yang dominan berasal dari segmen waktu awal dan tengah serta pita mel rendah, "
        "yang masuk akal karena energi vokal terkonsentrasi di sana. Pada DWT, energi subband detail "
        "level menengah dan segmen awal mendominasi.",
        first_indent=0.8,
    )
    figure(doc, FIGURES_DIR / "importance_dft.png", "Gambar 4.4  Feature importance DFT/FFT (top-20).", 12.5)
    figure(doc, FIGURES_DIR / "importance_dwt.png", "Gambar 4.5  Feature importance DWT (top-20).", 12.5)

    doc.add_heading("4.5  Uji McNemar", level=2)
    para(
        doc,
        f"Pada test set, terdapat b = {MCNEMAR['b']} sampel yang benar menurut DFT tetapi salah "
        f"menurut DWT, dan c = {MCNEMAR['c']} sampel yang benar menurut DWT tetapi salah menurut DFT. "
        f"Nilai chi-square = {MCNEMAR['statistic']:.3f} dengan p-value < 0,001. Karena p < 0,05, "
        "hipotesis nol bahwa kedua model memiliki performa setara ditolak. Dengan demikian, keunggulan "
        "DFT/FFT pada eksperimen ini signifikan secara statistik.",
        first_indent=0.8,
    )
    table(
        doc,
        ["Komponen", "Nilai"],
        [
            ["b (DFT benar, DWT salah)", str(MCNEMAR["b"])],
            ["c (DWT benar, DFT salah)", str(MCNEMAR["c"])],
            ["Chi-square", f"{MCNEMAR['statistic']:.3f}"],
            ["p-value", "< 0,001" if MCNEMAR["p_value"] < 0.001 else f"{MCNEMAR['p_value']:.4g}"],
        ],
        widths=[7.0, 4.0],
    )
    caption(doc, "Tabel 4.2  Hasil uji McNemar DFT vs DWT.", "Tabel")

    doc.add_heading("4.6  Pengaruh Jumlah Pohon", level=2)
    para(
        doc,
        "Gambar 4.6 menunjukkan pengaruh n_estimators terhadap macro F1. Penambahan pohon dari 50 "
        "ke 100 memberikan perbaikan yang jelas, sedangkan penambahan berikutnya memberikan perbaikan "
        "kecil dengan waktu latih yang meningkat. Nilai 100 pohon dipilih sebagai kompromi antara "
        "akurasi, ukuran model, dan waktu inferensi.",
        first_indent=0.8,
    )
    figure(doc, FIGURES_DIR / "experiment_n_estimators.png", "Gambar 4.6  Pengaruh n_estimators terhadap macro F1.", 13.0)

    doc.add_heading("4.7  Ukuran Model dan Latency", level=2)
    sizes = {}
    for name in ["dft", "dwt", "fusion"]:
        path = ARTIFACTS / "models" / f"{name}_rf.joblib"
        sizes[name] = path.stat().st_size / (1024 * 1024) if path.exists() else 0.0
    table(
        doc,
        ["Model", "Ukuran file (MB)", "Latency (ms/klip)", "Waktu latih (s)"],
        [
            [name.upper(), f"{sizes[name]:.1f}", f"{MODELS[name]['latency_ms_per_clip']:.3f}",
             f"{MODELS[name]['train_time_s']:.1f}"]
            for name in ["dft", "dwt", "fusion"]
        ],
        widths=[2.5, 4.0, 4.0, 3.5],
    )
    caption(doc, "Tabel 4.3  Ukuran model dan biaya komputasi.", "Tabel")
    para(
        doc,
        "Latency inferensi ketiga model berada di bawah 0,2 ms per klip pada CPU pengujian, jauh "
        "lebih cepat daripada durasi audio satu detik. Dengan demikian, biaya dominan pada aplikasi "
        "justru berasal dari ekstraksi fitur dan I/O audio, bukan dari Random Forest.",
        first_indent=0.8,
    )

    doc.add_heading("4.8  Implementasi Dashboard", level=2)
    para(
        doc,
        "Dashboard Streamlit diuji pada browser Chromium. Halaman Beranda merangkum metrik dan "
        "konfigurasi. Halaman Prediksi menerima audio, menampilkan analisis sinyal, dan memberikan "
        "top-3 prediksi. Halaman Perbandingan menyajikan confusion matrix dan uji McNemar. Halaman "
        "Eksperimen menampilkan distribusi data dan kurva parameter.",
        first_indent=0.8,
    )
    figure(doc, SCREENSHOTS / "main_01_beranda.png", "Gambar 4.7  Halaman Beranda dashboard.", 15.0)
    figure(doc, SCREENSHOTS / "main_02_prediksi.png", "Gambar 4.8  Halaman Prediksi dengan contoh kata yes.", 15.0)
    figure(doc, SCREENSHOTS / "main_03_perbandingan.png", "Gambar 4.9  Halaman Perbandingan model.", 15.0)
    figure(doc, SCREENSHOTS / "main_04_eksperimen.png", "Gambar 4.10  Halaman Eksperimen dan dataset.", 15.0)

    doc.add_heading("4.9  Pembahasan", level=2)
    para(
        doc,
        "Hasil menunjukkan DFT/FFT lebih unggul daripada DWT pada tugas ini. Salah satu penjelasan "
        "adalah sifat kata pendek yang informasinya banyak ditentukan oleh distribusi energi pada "
        "pita frekuensi tertentu. Log-mel band energy dengan temporal pooling mempertahankan detail "
        "spektral sekaligus dinamika waktu, sehingga Random Forest memiliki pemisah yang lebih kaya. "
        "DWT, di sisi lain, lebih efisien secara dimensi (112 fitur versus 734 fitur), tetapi "
        "resolusi frekuensinya pada level rendah kurang halus untuk membedakan kata yang mirip.",
        first_indent=0.8,
    )
    para(
        doc,
        "Fusion tidak mengungguli DFT murni. Hal ini dapat terjadi karena fitur DWT menambahkan "
        "dimensi yang tidak selalu relevan, sehingga pohon keputusan memiliki peluang lebih besar "
        "memilih split yang kurang informatif. Selain itu, jumlah fitur yang lebih besar meningkatkan "
        "variansi antar-pohon. Temuan ini menegaskan bahwa menambah representasi tidak otomatis "
        "meningkatkan performa; kualitas dan saling melengkapi fitur lebih penting.",
        first_indent=0.8,
    )
    para(
        doc,
        "Secara statistik, uji McNemar menolak kesetaraan kedua model. Namun, hasil ini berlaku "
        "untuk konfigurasi fitur dan dataset yang diuji. Kesimpulan tidak boleh digeneralisasi ke "
        "semua tugas audio, karena DWT dapat lebih unggul pada sinyal non-stasioner dengan transien "
        "kuat atau ketika ukuran model menjadi prioritas utama.",
        first_indent=0.8,
    )


def build_chapter5(doc: Document) -> None:
    chapter(doc, "BAB V  KESIMPULAN DAN SARAN")
    doc.add_heading("5.1  Kesimpulan", level=2)
    numbered(
        doc,
        [
            f"Fitur DFT/FFT yang dirancang menghasilkan akurasi {MODELS['dft']['accuracy'] * 100:.2f}% "
            f"dan macro F1 {MODELS['dft']['macro_f1']:.3f} pada test set sepuluh kata.",
            f"Fitur DWT wavelet {DWT_WAVELET} level {DWT_LEVEL} menghasilkan akurasi "
            f"{MODELS['dwt']['accuracy'] * 100:.2f}% dan macro F1 {MODELS['dwt']['macro_f1']:.3f}.",
            f"Fusion DFT+DWT menghasilkan akurasi {MODELS['fusion']['accuracy'] * 100:.2f}%, "
            "tidak melampaui DFT murni.",
            f"Uji McNemar menunjukkan perbedaan signifikan (chi-square = {MCNEMAR['statistic']:.3f}, "
            "p < 0,001), sehingga DFT/FFT lebih tepat untuk konfigurasi eksperimen ini.",
            "Dashboard Streamlit berhasil diimplementasikan dan mencakup prediksi, perbandingan, "
            "eksperimen, riwayat, serta metodologi.",
        ],
    )

    doc.add_heading("5.2  Saran", level=2)
    bullets(
        doc,
        [
            "Menambah jumlah kata dan pembicara untuk menguji generalisasi di luar sepuluh kata.",
            "Mencoba fitur DWT dengan wavelet dan level yang berbeda, atau kombinasi DWT dengan MFCC.",
            "Menerapkan augmentasi waktu dan pitch untuk meningkatkan ketahanan model.",
            "Membandingkan Random Forest dengan SVM, gradient boosting, atau model deep learning ringan.",
            "Menambahkan pengujian audio dari mikrofon secara langsung dan analisis noise dunia nyata.",
        ],
    )


def build_references(doc: Document) -> None:
    chapter(doc, "DAFTAR PUSTAKA")
    refs = [
        "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.",
        "McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: Audio and Music Signal Analysis in Python. Proceedings of the 14th Python in Science Conference.",
        "Mallat, S. (1989). A Theory for Multiresolution Signal Decomposition: The Wavelet Representation. IEEE Transactions on Pattern Analysis and Machine Intelligence, 11(7), 674-693.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
        "Proakis, J. G., & Manolakis, D. G. (2007). Digital Signal Processing: Principles, Algorithms, and Applications (4th ed.). Pearson.",
        "Warden, P. (2018). Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition. arXiv:1804.03209.",
        "Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nature Methods, 17, 261-272.",
        "Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. Computing in Science & Engineering, 9(3), 90-95.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_after = Pt(4)


def build_appendix(doc: Document) -> None:
    chapter(doc, "LAMPIRAN")
    doc.add_heading("Lampiran A  Struktur Proyek", level=2)
    tree = """tugas-mtk-3-akhir/
├── app.py                     # entry point Streamlit
├── pages/                     # 5 halaman dashboard
├── src/
│   ├── config.py              # konstanta & path
│   ├── audio_utils.py         # load, trim, normalisasi, WAV
│   ├── features_dft.py        # ekstraksi fitur DFT/FFT
│   ├── features_dwt.py        # ekstraksi fitur DWT
│   ├── inference.py           # load model & prediksi
│   ├── plots.py               # visualisasi
│   └── ui.py                  # komponen UI
├── scripts/
│   ├── prepare_data.py
│   ├── extract_features.py
│   ├── train_models.py
│   ├── run_experiments.py
│   ├── make_demo_samples.py
│   ├── capture_screenshots.py
│   ├── build_report.py
│   ├── build_poster.py
│   ├── build_video.py
│   ├── record_demo.py
│   └── finalize_links.py
├── artifacts/                 # model, metrik, figur, demo
├── data/processed/            # manifest & fitur .npz
├── assets/                    # screenshot & aset video
├── reports/                   # laporan, poster, video
├── requirements.txt
├── packages.txt               # dependensi sistem (Streamlit Cloud)
└── runtime.txt                # versi Python"""
    p = doc.add_paragraph()
    run = p.add_run(tree)
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)
    p.paragraph_format.line_spacing = 1.0

    doc.add_heading("Lampiran B  Cara Menjalankan", level=2)
    numbered(
        doc,
        [
            "Siapkan Python 3.12 dan buat virtual environment.",
            "Jalankan `pip install -r requirements.txt`.",
            "Unduh Speech Commands v0.02 dan letakkan di data/raw/speech_commands.",
            "Jalankan `python scripts/prepare_data.py`.",
            "Jalankan `python scripts/extract_features.py`.",
            "Jalankan `python scripts/train_models.py`.",
            "Jalankan `streamlit run app.py`.",
        ],
    )
    doc.add_page_break()
    doc.add_heading("Lampiran C  Tautan", level=2)
    repo_url = os.environ.get("REPO_URL", "https://github.com/USERNAME/tugas-mtk-3-akhir")
    app_url = os.environ.get("APP_URL", "https://USERNAME-tugas-mtk-3-akhir.streamlit.app")
    video_url = os.environ.get("VIDEO_URL", "https://youtu.be/VIDEO_ID")
    table(
        doc,
        ["Item", "Tautan"],
        [
            ["Poster", f"{repo_url}/blob/main/reports/Poster_Tugas_Matematika3_2126640012.pdf"],
            ["Video", video_url],
            ["Laporan", f"{repo_url}/blob/main/reports/Laporan_Tugas_Matematika3_2126640012.pdf"],
            ["Aplikasi", app_url],
            ["Kode", repo_url],
        ],
        widths=[3.5, 12.0],
    )
    para(doc, "Tautan di atas diperbarui mengikuti lokasi publikasi final.", italic=True, size=9.5)


def add_footer(doc: Document) -> None:
    for section in doc.sections:
        section.different_first_page_header_footer = True
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"{STUDENT_NAME} · {STUDENT_NRP} · {COURSE} · {ASSIGNMENT_CODE}  |  ")
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY
        add_page_number(p)


def main() -> None:
    doc = Document()
    style_document(doc)
    setup_page(doc)
    add_footer(doc)

    build_cover(doc)
    build_abstract(doc)
    build_chapter1(doc)
    build_chapter2(doc)
    build_chapter3(doc)
    build_chapter4(doc)
    build_chapter5(doc)
    build_references(doc)
    build_appendix(doc)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"[report] DOCX -> {OUT}")


if __name__ == "__main__":
    main()
