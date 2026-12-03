# Perbandingan DFT dan DWT pada Pengenalan Kata Pendek

**Studi komparatif representasi fitur DFT/FFT dan DWT dengan klasifikasi Random Forest**

| | |
|---|---|
| **Nama** | Prima Aldrin Hasan |
| **NRP** | 2126640012 |
| **Program Studi** | D4 Teknik Elektronika |
| **Mata Kuliah** | Matematika 3 |
| **Kode Soal** | SOAL RPL 26.12 |
| **Dosen Pengampu** | Ronny Susetyoko, S.Si., M.Si. |
| **Institusi** | Politeknik Elektronika Negeri Surabaya (PENS) |

---

## Ringkasan

Proyek ini membandingkan dua representasi sinyal wicara untuk **pengenalan kata pendek**:

- **DFT/FFT** — menangkap distribusi energi frekuensi melalui STFT, filterbank mel, dan deskriptor spektral.
- **DWT** — menangkap struktur multiresolusi melalui dekomposisi wavelet `db4` level 6.

Keduanya dilatih dengan **Random Forest yang identik** pada dataset **Speech Commands v0.02** dengan split resmi yang *speaker-disjoint*, sehingga perbedaan performa benar-benar berasal dari representasi fitur.

### Hasil pada test set (3.992 klip)

| Model | Fitur | Accuracy | Macro F1 | Val. accuracy | Latency |
|---|---:|---:|---:|---:|---:|
| **DFT / FFT** | 734 | **78,28 %** | **0,7840** | 79,93 % | 0,111 ms/klip |
| DWT | 112 | 69,69 % | 0,6971 | 71,00 % | 0,113 ms/klip |
| Fusion DFT + DWT | 846 | 76,88 % | 0,7702 | 77,83 % | 0,112 ms/klip |

**Uji McNemar (DFT vs DWT):** b = 574, c = 231, χ² = 145,30, p < 0,001.
Perbedaan DFT dan DWT **signifikan secara statistik** pada α = 0,05.

> Temuan utama: DFT/FFT unggul untuk kata pendek karena mempertahankan detail spektral halus.
> DWT 6,5× lebih ringkas (112 vs 734 fitur) dan tetap kompetitif, tetapi fusion tidak melampaui DFT murni.

---

## Dataset

**Speech Commands v0.02** (Google) — 10 kata target:
`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`.

| Split | Klip | Keterangan |
|---|---:|---|
| Train | 25.000 | 2.500 per kelas |
| Validation | 3.000 | 300 per kelas |
| Test | 3.992 | ±400 per kelas |
| **Total** | **31.992** | 2.482 pembicara unik |

Split mengikuti `validation_list.txt` dan `testing_list.txt` resmi sehingga tidak ada
pembicara yang muncul di lebih dari satu split.

Unduh dataset:

```bash
mkdir -p data/raw
wget http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz -O data/raw/speech_commands_v0.02.tar.gz
tar -xzf data/raw/speech_commands_v0.02.tar.gz -C data/raw/speech_commands
```

> Catatan: gunakan `http://`, bukan `https://`, karena sertifikat `download.tensorflow.org`
> tidak cocok dengan nama host pada beberapa lingkungan.

---

## Metodologi

### Preprocessing
1. Resampling ke **16 kHz**, konversi ke mono.
2. Pemotongan silence di awal/akhir.
3. Normalisasi amplitudo puncak.
4. Padding/pemotongan menjadi tepat **16.000 sampel (1 detik)**.

### Fitur DFT/FFT — 734 dimensi
- STFT: frame 25 ms, hop 10 ms, window Hann, `n_fft = 512`.
- 40 pita mel (20 Hz – 8 kHz), skala log.
- Temporal pooling 16 segmen × 40 pita = 640 fitur.
- Mean dan std tiap pita mel = 80 fitur.
- 7 deskriptor spektral (centroid, bandwidth, rolloff, flatness, flux, RMS, ZCR) × mean/std = 14 fitur.

### Fitur DWT — 112 dimensi
- Wavelet **Daubechies-4 (`db4`)**, level **6**.
- 8 statistik per subband (energi, energi relatif, std, mean absolut, maksimum, entropi, kurtosis, skewness).
- Energi relatif per 8 segmen waktu untuk setiap subband.

### Klasifier
Random Forest dengan konfigurasi identik untuk ketiga model:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=16,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)
```

Konfigurasi ini dipilih agar model cukup ringan untuk hosting dengan memori terbatas
(total ±72 MB untuk tiga model) tanpa mengorbankan performa secara berarti.

---

## Aplikasi Dashboard

Dashboard Streamlit memiliki enam halaman:

| Halaman | Isi |
|---|---|
| **Beranda** | Ringkasan proyek, metrik utama, pipeline, temuan |
| **Prediksi** | Upload WAV / pilih demo, waveform, spektrogram, spektrum DFT, energi subband DWT, top-3, perbandingan tiga model |
| **Perbandingan** | Tabel metrik, confusion matrix, F1 per kelas, feature importance, uji McNemar |
| **Eksperimen** | Distribusi kelas, contoh preprocessing, parameter model, kurva `n_estimators` |
| **Riwayat** | Riwayat prediksi tersimpan + ekspor CSV |
| **Metodologi** | Rumus DFT, DWT, Random Forest, dan batasan penelitian |

**Aplikasi:** <https://primajlpt-tugas-mtk-3-akhir.streamlit.app>

---

## Struktur Repositori

```
.
├── app.py                     # Entry point dashboard (Beranda)
├── pages/                     # 5 halaman Streamlit
├── src/
│   ├── config.py              # Path, kelas, parameter model, identitas
│   ├── audio_utils.py         # Load, preprocessing, kualitas audio
│   ├── features_dft.py        # Ekstraksi fitur DFT/FFT
│   ├── features_dwt.py        # Ekstraksi fitur DWT
│   ├── inference.py           # Load model & prediksi
│   ├── plots.py               # Visualisasi sinyal & evaluasi
│   └── ui.py                  # CSS, komponen, navigasi sidebar
├── scripts/
│   ├── prepare_data.py        # Manifest & split
│   ├── extract_features.py    # Ekstraksi fitur batch
│   ├── train_models.py        # Training, evaluasi, McNemar
│   ├── run_experiments.py     # Sweep n_estimators
│   ├── make_demo_samples.py   # Demo audio
│   ├── capture_screenshots.py # Screenshot dashboard
│   ├── build_report.py        # Laporan DOCX/PDF
│   ├── build_poster.py        # Poster A3 PDF/PNG
│   ├── build_video.py         # Video presentasi + subtitle
│   └── record_demo.py         # Rekaman layar dashboard
├── artifacts/
│   ├── models/                # dft_rf.joblib, dwt_rf.joblib, fusion_rf.joblib
│   ├── metrics/               # metrics.json, experiments.csv, McNemar
│   ├── figures/               # Confusion matrix, importance, kurva
│   ├── demo/                  # 10 contoh audio + index.json
│   └── history/               # Riwayat prediksi
├── data/processed/            # manifest.csv, feature_meta.json
├── reports/                   # Laporan, poster, video, subtitle
├── assets/                    # Screenshot & aset video
├── requirements.txt           # Dependensi runtime (Streamlit Cloud)
└── requirements-dev.txt       # Dependensi build (laporan, poster, video)
```

---

## Menjalankan Secara Lokal

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Buka <http://localhost:8501>.

Model dan artefak sudah disertakan di repositori, sehingga dashboard dapat langsung
dijalankan tanpa training ulang. Dataset mentah **tidak** disertakan karena berukuran ±3 GB.

### Reproduksi penuh (opsional)

```bash
python scripts/prepare_data.py       # manifest + split
python scripts/extract_features.py   # fitur DFT, DWT, fusion
python scripts/train_models.py       # training + evaluasi + McNemar
python scripts/run_experiments.py    # sweep n_estimators
```

---

## Deliverables

| Item | Berkas |
|---|---|
| Laporan | [`reports/Laporan_Tugas_Matematika3_2126640012.pdf`](reports/Laporan_Tugas_Matematika3_2126640012.pdf) |
| Poster A3 | [`reports/Poster_Tugas_Matematika3_2126640012.pdf`](reports/Poster_Tugas_Matematika3_2126640012.pdf) |
| Video presentasi | [`reports/Video_Tugas_Matematika3_2126640012.mp4`](reports/Video_Tugas_Matematika3_2126640012.mp4) |
| Video promosi 9:16 (70 dtk) | [`reports/Promo_Tugas_Matematika3_2126640012.mp4`](reports/Promo_Tugas_Matematika3_2126640012.mp4) |
| Video promosi 9:16 (57 dtk) | [`reports/Promo_Tugas_Matematika3_2126640012_60s.mp4`](reports/Promo_Tugas_Matematika3_2126640012_60s.mp4) |
| Video promosi 16:9 (70 dtk) | [`reports/Promo_Tugas_Matematika3_2126640012_16x9.mp4`](reports/Promo_Tugas_Matematika3_2126640012_16x9.mp4) |
| **Shorts + voice-over (56 dtk)** | [YouTube Shorts](https://youtu.be/FcF1tgPIbEA) · [`reports/Promo_Tugas_Matematika3_2126640012_vo.mp4`](reports/Promo_Tugas_Matematika3_2126640012_vo.mp4) |
| Subtitle | [`reports/Video_Tugas_Matematika3_2126640012.srt`](reports/Video_Tugas_Matematika3_2126640012.srt) |
| Aplikasi | <https://primajlpt-tugas-mtk-3-akhir.streamlit.app> |
| Kode | <https://github.com/primajlpt/tugas-mtk-3-akhir> |

---

## Video Promosi

Selain video presentasi akademik, tersedia video promosi untuk audiens umum: tanpa jargon,
memakai analogi “DFT = foto frekuensi” dan “DWT = zoom bertingkat”, lalu ditutup dengan demo
aplikasi dan QR.

| Versi | Durasi | Berkas |
|---|---:|---|
| 9:16 Reels/TikTok | 70 dtk | `reports/Promo_Tugas_Matematika3_2126640012.mp4` |
| 9:16 padat | 57 dtk | `reports/Promo_Tugas_Matematika3_2126640012_60s.mp4` |
| 16:9 YouTube | 70 dtk | `reports/Promo_Tugas_Matematika3_2126640012_16x9.mp4` |
| 9:16 voice-over sendiri + SFX | 56 dtk | [`YouTube Shorts`](https://youtu.be/FcF1tgPIbEA) · `reports/Promo_Tugas_Matematika3_2126640012_vo.mp4` |

Setiap versi punya subtitle `.srt` dan thumbnail sendiri. Bangun ulang dengan:

```bash
python scripts/build_promo.py                                  # 9:16 70 dtk
PROMO_VARIANT=short python scripts/build_promo.py              # 9:16 57 dtk
PROMO_VARIANT=wide  python scripts/build_promo.py              # 16:9
```

## Batasan

- Kosakata terbatas pada 10 kata berbahasa Inggris.
- Audio uji berasal dari domain Speech Commands; audio mikrofon dunia nyata dapat menurunkan akurasi.
- Split *speaker-disjoint* membuat evaluasi lebih ketat, sehingga angka tidak dapat dibandingkan langsung dengan model yang menggunakan split acak.
- Model Random Forest dibatasi kedalamannya agar ringan untuk deployment; model tanpa batas kedalaman dapat memberikan akurasi sedikit lebih tinggi dengan biaya memori jauh lebih besar.

---

## Lisensi

MIT License — lihat [`LICENSE`](LICENSE).

## Sitasi

```bibtex
@misc{hasan2026dftdwt,
  author = {Prima Aldrin Hasan},
  title  = {Perbandingan DFT dan DWT pada Pengenalan Kata Pendek},
  year   = {2026},
  note   = {Tugas Matematika 3, D4 Teknik Elektronika, Politeknik Elektronika Negeri Surabaya}
}
```
