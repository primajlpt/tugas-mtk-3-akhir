#!/usr/bin/env python
"""Build the 9:16 promo video (HTML timeline + TTS + original music)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ASSIGNMENT_CODE,
    INSTITUTION,
    PROGRAM,
    STUDENT_NAME,
    STUDENT_NRP,
)

ASSETS = ROOT / "assets" / "promo"
BUILD = ASSETS / "build"
BUILD.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports"
VARIANT = os.environ.get("PROMO_VARIANT", "long")
WIDE = VARIANT == "wide"
SUFFIX = "_60s" if VARIANT == "short" else ("_16x9" if WIDE else "")
FINAL = REPORTS / f"Promo_Tugas_Matematika3_2126640012{SUFFIX}.mp4"
SRT = REPORTS / f"Promo_Tugas_Matematika3_2126640012{SUFFIX}.srt"
THUMB = REPORTS / f"Promo_Tugas_Matematika3_2126640012{SUFFIX}_thumb.png"
VOICE = "id-ID-ArdiNeural"
RATE = "+10%"
APP_URL = "https://primajlpt-tugas-mtk-3-akhir.streamlit.app"
SR = 48_000

# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------
SCENES_LONG = [
    {
        "key": "01_hook",
        "kicker": "PENGENALAN KATA",
        "narration": (
            "Coba tebak. Satu detik suara, dan komputer bisa tahu kamu bilang apa. "
            "Gimana caranya?"
        ),
    },
    {
        "key": "02_mirip",
        "kicker": "MASALAHNYA",
        "narration": (
            "Masalahnya, banyak kata yang mirip. Left dan right bedanya tipis banget. "
            "Telinga kita bisa ketipu, apalagi komputer."
        ),
    },
    {
        "key": "03_dua_cara",
        "kicker": "DUA CARA MELIHAT SUARA",
        "narration": (
            "Di proyek ini, suara dilihat dengan dua cara. DFT itu kayak foto frekuensi, "
            "semua nada diambil sekaligus. Kalau DWT, dia zoom bertingkat, dari gambaran "
            "kasar sampai detail kecil."
        ),
    },
    {
        "key": "04_latihan",
        "kicker": "CARA BELAJARNYA",
        "narration": (
            "Sepuluh kata, dua puluh lima ribu contoh, dilatih pakai Random Forest. "
            "Anggap saja seratus pohon yang voting bareng."
        ),
    },
    {
        "key": "05_hasil",
        "kicker": "HASILNYA",
        "narration": (
            "Hasilnya? DFT dapat tujuh puluh delapan koma tiga persen. DWT tujuh puluh "
            "persen. DFT lebih jeli, dan bedanya bukan kebetulan."
        ),
    },
    {
        "key": "06_demo",
        "kicker": "COBA SENDIRI",
        "narration": (
            "Terus aku bikin web app-nya. Tinggal pilih audio, dan lihat, YES, hampir "
            "sembilan puluh persen yakin. DFT, DWT, dan gabungannya dibandingkan langsung."
        ),
    },
    {
        "key": "07_penutup",
        "kicker": "PENASARAN?",
        "narration": (
            "Penasaran? Coba sendiri lewat link di deskripsi. Dibuat oleh Prima Aldrin "
            "Hasan, Teknik Elektronika PENS."
        ),
    },
]

SCENES_SHORT = [
    {
        "key": "01_hook",
        "kicker": "PENGENALAN KATA",
        "narration": (
            "Coba tebak. Satu detik suara, dan komputer bisa tahu kamu bilang apa. "
            "Gimana caranya?"
        ),
    },
    {
        "key": "02_mirip",
        "kicker": "MASALAHNYA",
        "narration": (
            "Masalahnya, banyak kata yang mirip. Left dan right bedanya tipis. "
            "Telinga kita aja bisa ketipu."
        ),
    },
    {
        "key": "03_dua_cara",
        "kicker": "DUA CARA MELIHAT SUARA",
        "narration": (
            "Suara dilihat dengan dua cara. DFT itu kayak foto frekuensi. DWT itu zoom "
            "bertingkat, dari kasar sampai detail."
        ),
    },
    {
        "key": "04_latihan",
        "kicker": "CARA BELAJARNYA",
        "narration": (
            "Sepuluh kata, dua puluh lima ribu contoh, dilatih pakai Random Forest. "
            "Seratus pohon voting bareng."
        ),
    },
    {
        "key": "05_hasil",
        "kicker": "HASILNYA",
        "narration": (
            "Hasilnya, DFT dapat tujuh puluh delapan koma tiga persen. DWT tujuh puluh. "
            "DFT lebih jeli, dan bedanya nyata."
        ),
    },
    {
        "key": "06_demo",
        "kicker": "COBA SENDIRI",
        "narration": (
            "Aku bikin web app-nya. Tinggal pilih audio, dan lihat, YES, hampir sembilan "
            "puluh persen yakin."
        ),
    },
    {
        "key": "07_penutup",
        "kicker": "PENASARAN?",
        "narration": (
            "Penasaran? Coba sendiri di link deskripsi. Prima Aldrin Hasan, Teknik "
            "Elektronika PENS."
        ),
    },
]

SCENES = SCENES_SHORT if VARIANT == "short" else SCENES_LONG
GAP_IN = 0.15 if VARIANT == "short" else 0.25
GAP_OUT = 0.25 if VARIANT == "short" else 0.35
DEMO_RATE = 1.25 if VARIANT == "short" else 1.0


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def ffprobe_duration(path: Path) -> float:
    out = run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)]
    ).stdout.strip()
    return float(out)


# ---------------------------------------------------------------------------
# Narration
# ---------------------------------------------------------------------------
def synthesize() -> dict[str, dict]:
    info: dict[str, dict] = {}
    for scene in SCENES:
        key = scene["key"]
        mp3 = BUILD / f"{key}.mp3"
        srt = BUILD / f"{key}.srt"
        run(
            [
                "edge-tts", "--voice", VOICE, "--rate", RATE,
                "--text", scene["narration"],
                "--write-media", str(mp3), "--write-subtitles", str(srt),
                "--no-progress",
            ]
        )
        info[key] = {"audio": mp3, "duration": ffprobe_duration(mp3)}
        print(f"[tts] {key}: {info[key]['duration']:.1f}s")
    return info


def split_caption(text: str, max_len: int = 44) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[,.;:!?])\s+", text) if p.strip()]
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


def build_timeline(info: dict[str, dict]) -> dict:
    t = 0.0
    scenes = []
    captions = []
    for scene in SCENES:
        key = scene["key"]
        dur = info[key]["duration"] + GAP_IN + GAP_OUT
        start = t
        end = t + dur
        scenes.append({**scene, "start": round(start, 3), "end": round(end, 3), "duration": round(dur, 3)})
        chunks = split_caption(scene["narration"])
        total_chars = sum(len(c) for c in chunks) or 1
        cursor = start + GAP_IN
        span = info[key]["duration"]
        for chunk in chunks:
            chunk_dur = span * len(chunk) / total_chars
            captions.append(
                {"start": round(cursor, 3), "end": round(cursor + chunk_dur, 3), "text": chunk}
            )
            cursor += chunk_dur
        t = end
    return {"scenes": scenes, "captions": captions, "total": round(t, 3)}


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
def decode_mp3(path: Path, target: Path) -> np.ndarray:
    target.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-i", str(path), "-ar", str(SR), "-ac", "1", str(target)])
    data, sr = sf.read(target, dtype="float32")
    assert sr == SR
    return data


def make_music(total: float, bpm: float = 112.0) -> np.ndarray:
    """Generate a soft, original beat bed (stereo)."""
    n = int(total * SR)
    t = np.arange(n) / SR
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    beat = 60.0 / bpm
    bar = beat * 4

    # Chord progression: Am - F - C - G (roots in Hz)
    roots = [110.0, 87.31, 130.81, 98.0]
    chords = [
        [220.0, 261.63, 329.63],
        [174.61, 220.0, 261.63],
        [261.63, 329.63, 392.0],
        [196.0, 246.94, 293.66],
    ]

    def env(start: int, length: int, attack: float, release: float) -> np.ndarray:
        idx = np.arange(length) / SR
        a = np.clip(idx / max(attack, 1e-4), 0, 1)
        r = np.clip((length / SR - idx) / max(release, 1e-4), 0, 1)
        return a * r

    # Pad: one chord per bar, soft sine stack.
    pos = 0.0
    bar_idx = 0
    while pos < total:
        length = int(min(bar * 1.02, total - pos) * SR)
        if length <= 0:
            break
        start_i = int(pos * SR)
        e = env(start_i, length, 0.35, 0.5)
        for i, freq in enumerate(chords[bar_idx % 4]):
            wave = (
                np.sin(2 * np.pi * freq * np.arange(length) / SR)
                + 0.35 * np.sin(2 * np.pi * freq * 2 * np.arange(length) / SR)
            )
            pan = 0.35 + 0.3 * i
            left[start_i : start_i + length] += wave * e * 0.035 * (1.2 - pan)
            right[start_i : start_i + length] += wave * e * 0.035 * pan
        # Bass root, one octave down.
        wave = np.sin(2 * np.pi * roots[bar_idx % 4] * np.arange(length) / SR)
        left[start_i : start_i + length] += wave * e * 0.05
        right[start_i : start_i + length] += wave * e * 0.05
        pos += bar
        bar_idx += 1

    # Drums: kick on 1 and 3, clap on 2 and 4, hats on eighths.
    def add(sample: np.ndarray, at: float, gain: float, pan: float = 0.5) -> None:
        start = int(at * SR)
        if start >= n:
            return
        end = min(n, start + len(sample))
        left[start:end] += sample[: end - start] * gain * (1 - pan)
        right[start:end] += sample[: end - start] * gain * pan

    kick_len = int(0.32 * SR)
    kt = np.arange(kick_len) / SR
    kick = np.sin(2 * np.pi * (120 * np.exp(-kt * 26) + 45) * kt) * np.exp(-kt * 12)
    kick[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))

    rng = np.random.default_rng(7)
    hat_len = int(0.06 * SR)
    hat = rng.normal(0, 1, hat_len) * np.exp(-np.arange(hat_len) / SR * 70)
    hat = np.diff(hat, prepend=0)  # cheap high-pass

    clap_len = int(0.18 * SR)
    clap = rng.normal(0, 1, clap_len) * np.exp(-np.arange(clap_len) / SR * 22)
    clap = np.convolve(clap, np.ones(6) / 6, mode="same")

    beat_idx = 0
    while beat_idx * beat < total:
        at = beat_idx * beat
        if beat_idx % 4 in (0, 2):
            add(kick, at, 0.22)
        if beat_idx % 4 in (1, 3):
            add(clap, at, 0.07, pan=0.55)
        add(hat, at, 0.035, pan=0.35)
        add(hat, at + beat / 2, 0.02, pan=0.65)
        beat_idx += 1

    stereo = np.stack([left, right], axis=1)
    peak = np.max(np.abs(stereo)) or 1.0
    stereo = stereo / peak * 0.6
    # Gentle low-pass to soften the top end.
    kernel = np.ones(5) / 5
    for ch in range(2):
        stereo[:, ch] = np.convolve(stereo[:, ch], kernel, mode="same")
    return stereo.astype(np.float32)


def build_audio(info: dict[str, dict], timeline: dict) -> Path:
    total = timeline["total"]
    n = int(total * SR) + SR
    speech = np.zeros(n, dtype=np.float32)
    for scene in timeline["scenes"]:
        key = scene["key"]
        data = decode_mp3(info[key]["audio"], BUILD / f"{key}.wav")
        start = int((scene["start"] + GAP_IN) * SR)
        speech[start : start + len(data)] += data

    music = make_music(total + 1.0, 120.0 if VARIANT == "short" else 112.0)
    music = music[:n]
    if len(music) < n:
        music = np.pad(music, ((0, n - len(music)), (0, 0)))

    # Duck the music under speech using a smoothed envelope.
    env = np.abs(speech).reshape(-1, 1)
    win = int(0.12 * SR)
    kernel = np.ones(win) / win
    env = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 0, env)
    env = np.clip(env / (env.max() or 1), 0, 1)
    gain = 0.22 - 0.13 * env**0.5
    mix = speech[:, None] * 1.0 + music * gain

    peak = np.max(np.abs(mix)) or 1.0
    mix = mix / peak * 0.89
    out = BUILD / "master.wav"
    sf.write(out, mix.astype(np.float32), SR)
    print(f"[audio] {out} · {total:.1f}s")
    return out


# ---------------------------------------------------------------------------
# Demo clip
# ---------------------------------------------------------------------------
def prepare_demo(scene_duration: float) -> Path:
    suffix = "_short" if VARIANT == "short" else ""
    meta = json.loads((ASSETS / f"demo_meta{suffix}.json").read_text(encoding="utf-8"))
    trim = float(meta.get("trim", 0.0))
    src = ASSETS / f"demo_vertical{suffix}.webm"
    available = ffprobe_duration(src) - trim
    length = min(available, (scene_duration - 0.3) * DEMO_RATE)
    out = ASSETS / f"demo_promo{suffix}.mp4"
    run(
        [
            "ffmpeg", "-y", "-ss", f"{trim:.3f}", "-i", str(src), "-t", f"{length:.3f}",
            "-vf", "fps=30,scale=1080:1920:flags=lanczos", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", str(out),
        ]
    )
    print(f"[demo] {out} · {length:.1f}s")
    return out


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: 1080px; height: 1920px; overflow: hidden; }
body {
  font-family: 'Inter', sans-serif;
  background: #08111d;
  color: #f4f8fb;
}
.stage { position: relative; width: 1080px; height: 1920px; overflow: hidden; }
.txt, .viz { display: contents; }
.bg {
  position: absolute; inset: 0;
  background:
    radial-gradient(circle at 12% 4%, rgba(45,212,191,0.22), transparent 620px),
    radial-gradient(circle at 92% 20%, rgba(245,181,68,0.14), transparent 520px),
    radial-gradient(circle at 50% 100%, rgba(45,212,191,0.10), transparent 700px),
    #08111d;
}
.grid {
  position: absolute; inset: 0; opacity: 0.16;
  background-image: linear-gradient(rgba(255,255,255,0.08) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.08) 1px, transparent 1px);
  background-size: 90px 90px;
  mask-image: radial-gradient(circle at 50% 40%, black, transparent 78%);
}
.progress { position: absolute; top: 0; left: 0; height: 8px; background: linear-gradient(90deg,#2dd4bf,#f5b544); z-index: 40; }
.topbar {
  position: absolute; top: 78px; left: 76px; right: 76px;
  display: flex; justify-content: space-between; align-items: center;
  font-size: 22px; letter-spacing: 0.18em; text-transform: uppercase;
  color: #8fa6bb; font-weight: 700; z-index: 30;
}
.topbar b { color: #2dd4bf; }
.scene {
  position: absolute; inset: 0; z-index: 10;
  padding: 150px 76px 230px;
  display: flex; flex-direction: column; justify-content: center;
  opacity: 0; transform: scale(1.035) translateY(26px);
  transition: opacity 420ms ease, transform 700ms cubic-bezier(.2,.8,.2,1);
}
.scene.active { opacity: 1; transform: none; }
.kicker {
  font-size: 26px; font-weight: 800; letter-spacing: 0.2em;
  text-transform: uppercase; color: #2dd4bf;
  margin-bottom: 22px;
}
h1 {
  font-family: 'Montserrat', sans-serif;
  font-weight: 900; letter-spacing: -0.03em; line-height: 1.02;
  font-size: 104px; text-wrap: balance;
}
h1 em { font-style: normal; color: #f5b544; }
.sub { margin-top: 26px; font-size: 34px; color: #a9bccd; line-height: 1.4; font-weight: 500; }
.anim { opacity: 0; transform: translateY(34px); transition: opacity 520ms ease, transform 640ms cubic-bezier(.2,.8,.2,1); }
.scene.active .anim { opacity: 1; transform: none; }
.scene.active .anim:nth-child(2) { transition-delay: 80ms; }
.scene.active .anim:nth-child(3) { transition-delay: 170ms; }
.scene.active .anim:nth-child(4) { transition-delay: 260ms; }
.scene.active .anim:nth-child(5) { transition-delay: 350ms; }

.caption {
  position: absolute; left: 76px; right: 76px; bottom: 92px; z-index: 35;
  text-align: center; font-size: 42px; font-weight: 700; line-height: 1.28;
  color: #ffffff; letter-spacing: -0.01em;
  text-shadow: 0 4px 18px rgba(0,0,0,0.55);
  min-height: 120px;
}
.caption span { background: rgba(8,17,29,0.72); box-decoration-break: clone; -webkit-box-decoration-break: clone; padding: 8px 18px; border-radius: 12px; }
.brand {
  position: absolute; left: 76px; right: 76px; bottom: 34px; z-index: 35;
  display: flex; justify-content: space-between;
  font-size: 18px; color: #6f8699; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 600;
}

/* Hook */
.hook { justify-content: center; text-align: left; }
.wave { display: flex; align-items: center; gap: 10px; height: 190px; margin-bottom: 44px; }
.wave i {
  display: block; width: 14px; border-radius: 8px; background: linear-gradient(180deg,#2dd4bf,#0e7490);
  height: 20px; animation: pulse 900ms ease-in-out infinite alternate;
}
@keyframes pulse { from { height: 18px; opacity: .55; } to { height: 170px; opacity: 1; } }
.hook h1 { font-size: 150px; }
.hook .small { margin-top: 30px; font-size: 38px; color: #a9bccd; font-weight: 500; }

/* Cards */
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 60px; }
.card {
  background: rgba(255,255,255,0.05); border: 2px solid rgba(255,255,255,0.10);
  border-radius: 28px; padding: 22px; overflow: hidden;
}
.card img { width: 100%; height: 260px; object-fit: cover; border-radius: 16px; display: block; }
.card .tag { margin-top: 16px; font-family: 'Montserrat',sans-serif; font-weight: 900; font-size: 46px; letter-spacing: -0.02em; }
.card .note { margin-top: 4px; font-size: 24px; color: #93a8ba; }
.vs {
  position: absolute; left: 50%; transform: translateX(-50%);
  font-family: 'Montserrat',sans-serif; font-weight: 900; font-size: 42px;
  color: #f5b544; text-shadow: 0 0 30px rgba(245,181,68,0.5);
}

/* Two ways */
.ways { display: flex; flex-direction: column; gap: 26px; margin-top: 46px; }
.way { display: grid; grid-template-columns: 300px 1fr; gap: 26px; align-items: center; background: rgba(255,255,255,0.05); border: 2px solid rgba(255,255,255,0.10); border-radius: 30px; padding: 24px; }
.way img { width: 300px; height: 230px; object-fit: cover; border-radius: 18px; }
.way .label { font-size: 22px; letter-spacing: .18em; text-transform: uppercase; color: #2dd4bf; font-weight: 800; }
.way h3 { font-family:'Montserrat',sans-serif; font-size: 54px; font-weight: 900; letter-spacing: -0.02em; margin: 6px 0 8px; }
.way p { font-size: 27px; color: #a9bccd; line-height: 1.35; }
.way.dwt .label { color: #f5b544; }

/* Stats */
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 60px; }
.stat { background: rgba(255,255,255,0.05); border: 2px solid rgba(255,255,255,0.10); border-radius: 28px; padding: 30px 28px; }
.stat .v { font-family:'Montserrat',sans-serif; font-weight: 900; font-size: 92px; letter-spacing: -0.04em; color: #ffffff; }
.stat .k { font-size: 24px; color: #93a8ba; margin-top: 4px; }
.votes { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 46px; }
.votes i { width: 26px; height: 26px; border-radius: 50%; background: #2dd4bf; opacity: .85; }
.votes i:nth-child(3n) { background: #f5b544; }
.votes i:nth-child(4n) { background: #5eead4; }

/* Results */
.bars { margin-top: 66px; display: flex; flex-direction: column; gap: 34px; }
.bar-row .top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px; }
.bar-row .name { font-size: 32px; font-weight: 700; color: #dbe7f1; }
.bar-row .num { font-family:'Montserrat',sans-serif; font-weight: 900; font-size: 64px; letter-spacing: -0.03em; }
.bar { height: 42px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
.bar > div { height: 100%; width: 0; border-radius: 999px; transition: width 900ms cubic-bezier(.2,.8,.2,1); }
.bar.dft > div { background: linear-gradient(90deg,#2dd4bf,#67e8f9); }
.bar.dwt > div { background: linear-gradient(90deg,#f5b544,#fbbf24); }
.bar.fusion > div { background: linear-gradient(90deg,#64748b,#94a3b8); }
.badge {
  display: inline-flex; align-items: center; gap: 12px; margin-top: 44px;
  padding: 14px 26px; border-radius: 999px; background: rgba(45,212,191,0.12);
  border: 2px solid rgba(45,212,191,0.35); color: #5eead4;
  font-size: 26px; font-weight: 800; letter-spacing: 0.04em;
}

/* Demo */
.scene.demo { padding: 132px 76px 210px; justify-content: flex-start; }
.demo-head .kicker { margin-bottom: 10px; }
.demo-head h2 { font-family:'Montserrat',sans-serif; font-size: 58px; font-weight: 900; letter-spacing: -0.03em; line-height: 1.04; }
.phone {
  position: relative; margin: 36px auto 0; width: 900px; height: 1180px;
  border-radius: 46px; overflow: hidden; background: #000;
  border: 8px solid rgba(255,255,255,0.14);
  box-shadow: 0 40px 90px rgba(0,0,0,0.55);
}
.phone video { width: 100%; height: 100%; object-fit: cover; object-position: top center; display: block; }
.chip {
  position: absolute; left: 96px; bottom: 268px; z-index: 20;
  background: #ffffff; color: #08111d; border-radius: 24px; padding: 20px 28px;
  box-shadow: 0 24px 60px rgba(0,0,0,0.45);
  display: flex; align-items: center; gap: 18px;
}
.chip .dot { width: 16px; height: 16px; border-radius: 50%; background: #0f8b8d; }
.chip .t { font-size: 22px; color: #5b6b7c; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
.chip .v { font-family:'Montserrat',sans-serif; font-size: 46px; font-weight: 900; letter-spacing: -0.02em; }

/* CTA */
.cta { align-items: center; text-align: center; justify-content: center; }
.cta h1 { font-size: 122px; }
.qr { margin-top: 54px; background: #ffffff; padding: 18px; border-radius: 26px; }
.qr img { width: 340px; height: 340px; display: block; }
.url { margin-top: 34px; font-size: 28px; color: #a9bccd; word-break: break-all; max-width: 820px; }
.who { margin-top: 46px; font-size: 30px; color: #dbe7f1; line-height: 1.5; }
.who b { color: #ffffff; }
"""


def render_caption_layers(timeline: dict) -> str:
    # Captions are drawn by JS into a single node.
    return '<div class="caption" id="caption"></div>'


def scene_markup(scene: dict, index: int, demo: Path) -> str:
    key = scene["key"]
    kicker = scene["kicker"]
    if key == "01_hook":
        bars = "".join(
            f'<i style="animation-delay:{i * 37}ms;animation-duration:{700 + (i % 5) * 90}ms"></i>'
            for i in range(36)
        )
        return f"""
        <section class="scene hook" data-key="{key}">
          <div class="viz"><div class="wave">{bars}</div></div>
          <div class="txt">
            <h1 class="anim">1 detik.<br><em>1 kata.</em></h1>
            <div class="small anim">Gimana komputer bisa “dengar”?</div>
          </div>
        </section>"""
    if key == "02_mirip":
        return f"""
        <section class="scene" data-key="{key}">
          <div class="txt">
            <div class="kicker anim">{kicker}</div>
            <h1 class="anim">Kata mirip,<br><em>bedanya tipis.</em></h1>
            <div class="sub anim">Telinga bisa ketipu. Apalagi komputer.</div>
          </div>
          <div class="viz">
            <div class="pair anim">
              <div class="card"><img src="left_spec.png"><div class="tag">LEFT</div><div class="note">0,62 detik</div></div>
              <div class="card"><img src="right_spec.png"><div class="tag">RIGHT</div><div class="note">0,58 detik</div></div>
            </div>
          </div>
        </section>"""
    if key == "03_dua_cara":
        return f"""
        <section class="scene" data-key="{key}">
          <div class="txt">
            <div class="kicker anim">{kicker}</div>
            <h1 class="anim">Dua cara<br>melihat suara.</h1>
          </div>
          <div class="viz">
            <div class="ways">
              <div class="way anim"><img src="dft_photo.png"><div><div class="label">DFT</div><h3>Foto frekuensi</h3><p>Semua nada diambil sekaligus.</p></div></div>
              <div class="way dwt anim"><img src="dwt_pyramid.png"><div><div class="label">DWT</div><h3>Zoom bertingkat</h3><p>Dari kasar, turun ke detail kecil.</p></div></div>
            </div>
          </div>
        </section>"""
    if key == "04_latihan":
        dots = "".join("<i></i>" for _ in range(60))
        return f"""
        <section class="scene" data-key="{key}">
          <div class="txt">
            <div class="kicker anim">{kicker}</div>
            <h1 class="anim">Latih seratus<br><em>“pendengar”.</em></h1>
            <div class="sub anim">Random Forest: banyak pohon, voting bareng.</div>
          </div>
          <div class="viz">
            <div class="stats">
              <div class="stat anim"><div class="v" data-count="25000">0</div><div class="k">klip latihan</div></div>
              <div class="stat anim"><div class="v">10</div><div class="k">kata target</div></div>
            </div>
            <div class="votes anim">{dots}</div>
          </div>
        </section>"""
    if key == "05_hasil":
        return f"""
        <section class="scene" data-key="{key}">
          <div class="txt">
            <div class="kicker anim">{kicker}</div>
            <h1 class="anim">DFT lebih<br><em>jeli.</em></h1>
            <div class="badge anim">Beda nyata · p &lt; 0,001</div>
          </div>
          <div class="viz">
            <div class="bars">
              <div class="bar-row anim"><div class="top"><span class="name">DFT / FFT</span><span class="num" data-num="78.3">0%</span></div><div class="bar dft"><div data-w="78.3"></div></div></div>
              <div class="bar-row anim"><div class="top"><span class="name">DWT</span><span class="num" data-num="69.7">0%</span></div><div class="bar dwt"><div data-w="69.7"></div></div></div>
              <div class="bar-row anim"><div class="top"><span class="name">Gabungan</span><span class="num" data-num="76.9">0%</span></div><div class="bar fusion"><div data-w="76.9"></div></div></div>
            </div>
          </div>
        </section>"""
    if key == "06_demo":
        return f"""
        <section class="scene demo" data-key="{key}">
          <div class="txt demo-head">
            <div class="kicker">{kicker}</div>
            <h2>Web app-nya<br>sudah jadi.</h2>
          </div>
          <div class="viz">
            <div class="phone">
              <video id="demo-video" src="{demo.name}" muted playsinline preload="auto"></video>
            </div>
            <div class="chip"><span class="dot"></span><div><div class="t">Prediksi DFT</div><div class="v">YES · 89,6%</div></div></div>
          </div>
        </section>"""
    if key == "07_penutup":
        return f"""
        <section class="scene cta" data-key="{key}">
          <div class="txt">
            <div class="kicker anim">PENASARAN?</div>
            <h1 class="anim">Coba<br><em>sendiri.</em></h1>
            <div class="url anim">{APP_URL}</div>
            <div class="who anim"><b>{STUDENT_NAME}</b> · {STUDENT_NRP}<br>{PROGRAM} · {INSTITUTION}</div>
          </div>
          <div class="viz"><div class="qr anim"><img src="qr_app.png"></div></div>
        </section>"""
    return ""


WIDE_CSS = """
html, body { width: 1920px; height: 1080px; }
.stage { width: 1920px; height: 1080px; }
.scene {
  padding: 96px 110px 132px;
  display: grid; grid-template-columns: 1.02fr 0.98fr;
  column-gap: 64px; align-content: center; align-items: center;
}
.scene.demo { padding: 72px 110px 120px; }
.topbar { top: 40px; left: 110px; right: 110px; font-size: 17px; }
.caption { left: 110px; right: 110px; bottom: 44px; font-size: 27px; min-height: 64px; }
.caption span { padding: 6px 14px; border-radius: 10px; }
.brand { left: 110px; right: 110px; bottom: 10px; font-size: 13px; }
.kicker { font-size: 18px; margin-bottom: 12px; }
h1 { font-size: 86px; }
.sub { font-size: 23px; margin-top: 18px; }
.txt { grid-column: 1; display: flex; flex-direction: column; align-items: flex-start; justify-content: center; }
.viz { grid-column: 2; display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative; width: 100%; }

.hook h1 { font-size: 112px; }
.hook .viz { align-items: center; }
.wave { height: 320px; gap: 8px; margin-bottom: 0; }
.wave i { width: 10px; }
.hook .small { font-size: 26px; margin-top: 20px; }

.pair { margin-top: 0; width: 100%; gap: 16px; }
.card { padding: 14px; border-radius: 20px; }
.card img { height: 220px; }
.card .tag { font-size: 30px; margin-top: 10px; }
.card .note { font-size: 15px; }

.ways { margin-top: 0; gap: 16px; width: 100%; }
.way { grid-template-columns: 210px 1fr; gap: 18px; padding: 14px; border-radius: 22px; }
.way img { width: 210px; height: 158px; }
.way h3 { font-size: 34px; margin: 4px 0 4px; }
.way p { font-size: 18px; }
.way .label { font-size: 14px; }

.stats { margin-top: 0; gap: 14px; width: 100%; }
.stat { padding: 18px 20px; border-radius: 20px; }
.stat .v { font-size: 64px; }
.stat .k { font-size: 16px; }
.votes { margin-top: 20px; gap: 8px; }
.votes i { width: 15px; height: 15px; }

.bars { margin-top: 0; gap: 22px; width: 100%; }
.bar-row .name { font-size: 22px; }
.bar-row .num { font-size: 42px; }
.bar { height: 24px; }
.badge { margin-top: 26px; font-size: 18px; padding: 10px 18px; }

.demo-head h2 { font-size: 46px; }
.phone { width: 540px; height: 700px; margin: 0; border-radius: 30px; border-width: 6px; }
.chip { left: -18px; bottom: 22px; padding: 12px 16px; border-radius: 16px; gap: 10px; }
.chip .t { font-size: 12px; }
.chip .v { font-size: 27px; }
.chip .dot { width: 10px; height: 10px; }

.cta .txt { align-items: flex-start; text-align: left; }
.cta h1 { font-size: 104px; }
.qr { margin-top: 0; padding: 12px; border-radius: 20px; }
.qr img { width: 262px; height: 262px; }
.url { font-size: 17px; margin-top: 18px; max-width: 520px; }
.who { font-size: 20px; margin-top: 18px; }
"""


def build_html(timeline: dict, demo: Path) -> Path:
    scenes_html = "\n".join(scene_markup(s, i, demo) for i, s in enumerate(timeline["scenes"], start=1))
    payload = json.dumps(timeline, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<style>{CSS}{WIDE_CSS if WIDE else ""}</style></head>
<body>
<div class="stage">
  <div class="bg"></div><div class="grid"></div>
  <div class="progress" id="progress"></div>
  <div class="topbar"><div><b>PENS</b> · Matematika 3</div><div>DFT vs DWT</div></div>
  {scenes_html}
  <div class="caption" id="caption"></div>
  <div class="brand"><div>{STUDENT_NAME} · {STUDENT_NRP}</div><div>{ASSIGNMENT_CODE}</div></div>
</div>
<script>
const TIMELINE = {payload};
const scenes = [...document.querySelectorAll('.scene')];
const caption = document.getElementById('caption');
const progress = document.getElementById('progress');
const demo = document.getElementById('demo-video');
let started = null, demoPlayed = false;

function fmtCount(v) {{ return v.toLocaleString('id-ID'); }}

function start() {{
  started = performance.now();
  requestAnimationFrame(tick);
}}

function tick(now) {{
  const t = (now - started) / 1000;
  progress.style.width = Math.min(100, (t / TIMELINE.total) * 100) + '%';
  TIMELINE.scenes.forEach((s, i) => {{
    const el = scenes[i];
    const on = t >= s.start && t < s.end;
    el.classList.toggle('active', on);
    if (on && s.key === '04_latihan') {{
      const counter = el.querySelector('[data-count]');
      if (counter) {{
        const p = Math.min(1, Math.max(0, (t - s.start - 0.3) / 1.4));
        const eased = 1 - Math.pow(1 - p, 3);
        counter.textContent = fmtCount(Math.round(25000 * eased));
      }}
    }}
    if (on && s.key === '05_hasil') {{
      const p = Math.min(1, Math.max(0, (t - s.start - 0.35) / 1.2));
      const eased = 1 - Math.pow(1 - p, 3);
      el.querySelectorAll('[data-w]').forEach(bar => {{
        bar.style.width = (parseFloat(bar.dataset.w) * eased) + '%';
      }});
      el.querySelectorAll('[data-num]').forEach(num => {{
        num.textContent = (parseFloat(num.dataset.num) * eased).toFixed(1).replace('.', ',') + '%';
      }});
    }}
    if (s.key === '06_demo') {{
      if (on && !demoPlayed) {{ demoPlayed = true; demo.playbackRate = {DEMO_RATE}; demo.currentTime = 0; demo.play().catch(() => {{}}); }}
      if (!on && demoPlayed) {{ demo.pause(); }}
    }}
  }});
  const cap = TIMELINE.captions.find(c => t >= c.start && t < c.end);
  if (cap) {{
    if (caption.dataset.text !== cap.text) {{
      caption.dataset.text = cap.text;
      caption.innerHTML = '<span>' + cap.text + '</span>';
    }}
  }}
  if (t < TIMELINE.total + 1) requestAnimationFrame(tick);
}}

window.start = start;
</script>
</body></html>"""
    path = ASSETS / "promo.html"
    path.write_text(html, encoding="utf-8")
    return path


async def record(html_path: Path, timeline: dict) -> dict:
    import time

    wall_start = time.monotonic()
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        size = {"width": 1920, "height": 1080} if WIDE else {"width": 1080, "height": 1920}
        context = await browser.new_context(
            viewport=size,
            record_video_dir=str(BUILD / "raw"),
            record_video_size=size,
        )
        page = await context.new_page()
        await page.goto(html_path.as_uri(), wait_until="networkidle")
        await page.wait_for_timeout(1200)
        await page.evaluate("() => document.fonts.ready.then(() => true)")
        preroll = time.monotonic() - wall_start
        await page.evaluate("window.start()")
        await page.wait_for_timeout(int((timeline["total"] + 0.7) * 1000))
        video = page.video
        await context.close()
        await browser.close()
        raw = await video.path()
        target = BUILD / "promo_raw.webm"
        target.write_bytes(Path(raw).read_bytes())
        return {"path": target, "preroll": preroll}


def mux(raw: Path, preroll: float, audio: Path, total: float) -> None:
    run(
        [
            "ffmpeg", "-y", "-ss", f"{max(0.0, preroll - 0.05):.3f}", "-i", str(raw),
            "-i", str(audio),
            "-t", f"{total:.3f}",
            "-vf", "fps=30,scale=1920:1080:flags=lanczos,format=yuv420p" if WIDE else "fps=30,scale=1080:1920:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(FINAL),
        ]
    )
    print(f"[video] {FINAL} · {ffprobe_duration(FINAL):.1f}s")


def write_srt(timeline: dict) -> None:
    def ts(sec: float) -> str:
        ms = int(round(sec * 1000))
        h, rem = divmod(ms, 3_600_000)
        m, rem = divmod(rem, 60_000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines = []
    for i, cap in enumerate(timeline["captions"], start=1):
        lines.append(f"{i}\n{ts(cap['start'])} --> {ts(cap['end'])}\n{cap['text']}\n")
    SRT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[srt] {SRT}")


def thumbnail() -> None:
    run(["ffmpeg", "-y", "-ss", "1.6", "-i", str(FINAL), "-frames:v", "1", str(THUMB)])
    print(f"[thumb] {THUMB}")


def main() -> None:
    info = synthesize()
    timeline = build_timeline(info)
    print(f"[timeline] total {timeline['total']:.1f}s")
    demo_scene = next(s for s in timeline["scenes"] if s["key"] == "06_demo")
    demo = prepare_demo(demo_scene["duration"])
    audio = build_audio(info, timeline)
    html_path = build_html(timeline, demo)
    rec = asyncio.run(record(html_path, timeline))
    mux(rec["path"], rec["preroll"], audio, timeline["total"])
    write_srt(timeline)
    thumbnail()
    print("[promo] done")


if __name__ == "__main__":
    main()
