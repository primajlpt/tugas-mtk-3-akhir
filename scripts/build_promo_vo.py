#!/usr/bin/env python
"""Build the 9:16 Shorts promo using Prima's own voice-over + sound effects."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.build_promo as bp  # noqa: E402
from src.config import (  # noqa: E402
    ASSIGNMENT_CODE,
    INSTITUTION,
    PROGRAM,
    STUDENT_NAME,
    STUDENT_NRP,
)

ASSETS = ROOT / "assets" / "promo"
BUILD = ASSETS / "build_vo"
BUILD.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports"
FINAL = REPORTS / "Promo_Tugas_Matematika3_2126640012_vo.mp4"
SRT = REPORTS / "Promo_Tugas_Matematika3_2126640012_vo.srt"
THUMB = REPORTS / "Promo_Tugas_Matematika3_2126640012_vo_thumb.png"
VOICE = ROOT / "voice-over.mp4"
APP_URL = "https://primajlpt-tugas-mtk-3-akhir.streamlit.app"
SR = 48_000
DEMO_RATE = 1.1

# Paragraph boundaries detected from word-level alignment.
BOUNDS = [0.0, 8.50, 15.46, 24.90, 32.68, 41.62, 49.70]
END = 55.17

PARAS = [
    "Saya Prima Aldrin Hasan akan menjelaskan bagaimana caranya komputer bisa mendengar atau mengenali kata dengan DFT dan DWT",
    "Mirip seperti manusia, jika pendengaran manusia bisa membedakan antara kata 1 dan kata lain, maka komputer juga begitu.",
    "Komputer mengenali suara dengan cara melihat gelombang. Pada DFT komputer melihat frekuensinya, pada DWT komputer melihat komponen suaranya yang sudah dipecah",
    "Dengan Metode Random Forest, komputer belajar bunyi dari setiap kata, kata itu diberi label bunyinya apa, komputer pun mempelajarinya",
    "Berdasarkan percobaan, DFT ternyata lebih akurat dalam mengenali bunyi kata, ini karena DFT memiliki proses yang lebih detail dalam mengenali komponen suara",
    "Web app penerapannya bisa teman-teman akses untuk pembelajaran, masukkan audio dan tes apakah sistemnya bisa mengenali kata",
    "Scan QR Code dibawah ini untuk akses mini-projectnya, Selamat belajar",
]

WORDS = json.loads((ASSETS / "vo_words.json").read_text(encoding="utf-8"))


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


# ---------------------------------------------------------------------------
# Timeline
# ---------------------------------------------------------------------------
def split_caption(text: str, max_len: int = 42) -> list[str]:
    words = text.split()
    chunks: list[str] = []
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


def build_timeline() -> dict:
    scenes = []
    captions = []
    for i, para in enumerate(PARAS):
        start = BOUNDS[i]
        end = BOUNDS[i + 1] if i + 1 < len(BOUNDS) else END
        scenes.append({"key": f"{i+1:02d}", "start": round(start, 3), "end": round(end, 3)})

        para_words = [w for w in WORDS if start <= w[0] < end]
        chunks = split_caption(para)
        total = len(para.split())
        cursor = 0
        for chunk in chunks:
            count = len(chunk.split())
            first = min(len(para_words) - 1, round(cursor * len(para_words) / max(total, 1)))
            last = min(len(para_words) - 1, round((cursor + count) * len(para_words) / max(total, 1)))
            t0 = para_words[first][0] if para_words else start
            t1 = para_words[last][0] if para_words else end
            if t1 <= t0:
                t1 = min(end, t0 + 1.2)
            captions.append({"start": round(max(start, t0 - 0.05), 3), "end": round(t1, 3), "text": chunk})
            cursor += count
    captions.sort(key=lambda c: c["start"])
    for i in range(len(captions) - 1):
        if captions[i]["end"] > captions[i + 1]["start"]:
            captions[i]["end"] = round(max(captions[i]["start"] + 0.4, captions[i + 1]["start"] - 0.02), 3)
    if captions:
        captions[-1]["end"] = round(END + 0.35, 3)
    return {"scenes": scenes, "captions": captions, "total": round(END + 0.75, 3)}


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
def envelope(n: int, attack: float, release: float, sr: int = SR) -> np.ndarray:
    idx = np.arange(n) / sr
    dur = n / sr
    a = np.clip(idx / max(attack, 1e-4), 0, 1)
    r = np.clip((dur - idx) / max(release, 1e-4), 0, 1)
    return (a * r).astype(np.float32)


def whoosh(dur: float = 0.55) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = np.random.default_rng(3).normal(0, 1, n).astype(np.float32)
    # Simple sweep: blend low-passed and high-passed noise over time.
    low = np.convolve(noise, np.ones(24) / 24, mode="same")
    high = noise - low
    mix = low * (1 - t / dur) + high * (t / dur)
    return (mix * envelope(n, 0.12, 0.35) * 0.5).astype(np.float32)


def tick(freq: float = 1500.0, dur: float = 0.07) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * freq * t) * np.exp(-t * 55) * 0.5).astype(np.float32)


def riser(dur: float = 1.4) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = np.random.default_rng(9).normal(0, 1, n).astype(np.float32)
    smooth = np.convolve(noise, np.ones(8) / 8, mode="same")
    sweep = np.sin(2 * np.pi * (180 + 520 * (t / dur) ** 2) * t) * 0.25
    return ((smooth * 0.6 + sweep) * (t / dur) ** 2 * envelope(n, 0.4, 0.15)).astype(np.float32)


def ding() -> np.ndarray:
    dur = 0.9
    n = int(dur * SR)
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * 880 * t) * np.exp(-t * 4) + 0.55 * np.sin(2 * np.pi * 1320 * t) * np.exp(-t * 6)
    return (tone * envelope(n, 0.005, 0.25) * 0.35).astype(np.float32)


def click() -> np.ndarray:
    dur = 0.09
    n = int(dur * SR)
    t = np.arange(n) / SR
    tone = np.sin(2 * np.pi * 2400 * t) * np.exp(-t * 90)
    return (tone * 0.4).astype(np.float32)


def build_audio(timeline: dict) -> Path:
    run(["ffmpeg", "-y", "-i", str(VOICE), "-ar", str(SR), "-ac", "1", str(BUILD / "vo.wav")])
    vo, sr = sf.read(BUILD / "vo.wav", dtype="float32")
    assert sr == SR
    n = int(timeline["total"] * SR) + SR
    track = np.zeros(n, dtype=np.float32)
    track[: len(vo)] += vo

    # Clean up the voice: remove rumble and even out level.
    run(
        [
            "ffmpeg", "-y", "-i", str(BUILD / "vo.wav"),
            "-af", "highpass=f=70,acompressor=threshold=-18dB:ratio=3:attack=8:release=120,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", str(SR), "-ac", "1", str(BUILD / "vo_proc.wav"),
        ]
    )
    vo, _ = sf.read(BUILD / "vo_proc.wav", dtype="float32")
    track = np.zeros(n, dtype=np.float32)
    track[: len(vo)] += vo * 1.35

    def place(sample: np.ndarray, at: float, gain: float) -> None:
        start = int(at * SR)
        if start < 0 or start >= n:
            return
        end = min(n, start + len(sample))
        track[start:end] += sample[: end - start] * gain

    starts = [s["start"] for s in timeline["scenes"]]
    w = whoosh()
    for idx, st in enumerate(starts):
        if idx == 0:
            continue
        place(w, st - 0.28, 0.30)
    place(riser(1.5), starts[4] - 1.3, 0.22)
    for k in range(10):
        place(tick(1400 + 60 * k), starts[3] + 0.35 + k * 0.16, 0.16)
    for k in range(8):
        place(tick(1800), starts[4] + 0.30 + k * 0.12, 0.13)
    place(ding(), starts[5] + 0.9, 0.30)
    place(click(), starts[6] + 0.15, 0.25)
    place(click(), starts[6] + 0.55, 0.18)

    peak = float(np.max(np.abs(track))) or 1.0
    track = track / peak * 0.93
    stereo = np.stack([track, track], axis=1)
    out = BUILD / "master_vo.wav"
    sf.write(out, stereo.astype(np.float32), SR)
    print(f"[audio] {out} · {timeline['total']:.1f}s")
    return out


# ---------------------------------------------------------------------------
# Demo clip
# ---------------------------------------------------------------------------
def prepare_demo(scene_duration: float) -> Path:
    meta = json.loads((ASSETS / "demo_meta_short.json").read_text(encoding="utf-8"))
    trim = float(meta.get("trim", 0.0))
    src = ASSETS / "demo_vertical_short.webm"
    length = min(float(bp.ffprobe_duration(src)) - trim, (scene_duration - 0.2) * DEMO_RATE)
    out = ASSETS / "demo_vo.mp4"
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
# Markup
# ---------------------------------------------------------------------------
def scene_markup(scene: dict, index: int, demo: Path) -> str:
    key = scene["key"]
    if key == "01":
        bars = "".join(
            f'<i style="animation-delay:{i * 37}ms;animation-duration:{700 + (i % 5) * 90}ms"></i>'
            for i in range(36)
        )
        return f"""
        <section class="scene hook" data-key="{key}">
          <div class="wave">{bars}</div>
          <h1 class="anim">1 detik.<br><em>1 kata.</em></h1>
          <div class="small anim">Gimana komputer bisa “dengar”?</div>
        </section>"""
    if key == "02":
        return f"""
        <section class="scene" data-key="{key}">
          <div class="kicker anim">MANUSIA VS KOMPUTER</div>
          <h1 class="anim">Manusia bisa.<br><em>Komputer juga.</em></h1>
          <div class="pair anim">
            <div class="card"><img src="left_spec.png"><div class="tag">LEFT</div><div class="note">0,62 detik</div></div>
            <div class="card"><img src="right_spec.png"><div class="tag">RIGHT</div><div class="note">0,58 detik</div></div>
          </div>
          <div class="sub anim" style="margin-top:30px;">Membedakan kata yang mirip itu susah.</div>
        </section>"""
    if key == "03":
        return f"""
        <section class="scene" data-key="{key}">
          <div class="kicker anim">CARA KOMPUTER MELIHAT SUARA</div>
          <h1 class="anim" style="font-size:86px;">Dua cara<br>melihat suara.</h1>
          <div class="ways">
            <div class="way anim"><img src="dft_photo.png"><div><div class="label">DFT</div><h3>Lihat frekuensi</h3><p>Semua nada diambil sekaligus.</p></div></div>
            <div class="way dwt anim"><img src="dwt_pyramid.png"><div><div class="label">DWT</div><h3>Komponen dipecah</h3><p>Dari kasar, turun ke detail kecil.</p></div></div>
          </div>
        </section>"""
    if key == "04":
        dots = "".join("<i></i>" for _ in range(60))
        return f"""
        <section class="scene" data-key="{key}">
          <div class="kicker anim">RANDOM FOREST</div>
          <h1 class="anim" style="font-size:92px;">Belajar dari<br><em>label.</em></h1>
          <div class="stats">
            <div class="stat anim"><div class="v" data-count="25000">0</div><div class="k">klip latihan</div></div>
            <div class="stat anim"><div class="v">10</div><div class="k">kata target</div></div>
          </div>
          <div class="votes anim">{dots}</div>
          <div class="sub anim">Tiap kata punya label bunyi.</div>
        </section>"""
    if key == "05":
        return f"""
        <section class="scene" data-key="{key}">
          <div class="kicker anim">HASILNYA</div>
          <h1 class="anim" style="font-size:92px;">DFT lebih<br><em>akurat.</em></h1>
          <div class="bars">
            <div class="bar-row anim"><div class="top"><span class="name">DFT / FFT</span><span class="num" data-num="78.3">0%</span></div><div class="bar dft"><div data-w="78.3"></div></div></div>
            <div class="bar-row anim"><div class="top"><span class="name">DWT</span><span class="num" data-num="69.7">0%</span></div><div class="bar dwt"><div data-w="69.7"></div></div></div>
            <div class="bar-row anim"><div class="top"><span class="name">Gabungan</span><span class="num" data-num="76.9">0%</span></div><div class="bar fusion"><div data-w="76.9"></div></div></div>
          </div>
          <div class="badge anim">Selisih 8,6 poin</div>
        </section>"""
    if key == "06":
        return f"""
        <section class="scene demo" data-key="{key}">
          <div class="demo-head">
            <div class="kicker">WEB APP</div>
            <h2>Coba<br>sendiri.</h2>
          </div>
          <div class="phone">
            <video id="demo-video" src="{demo.name}" muted playsinline preload="auto"></video>
          </div>
          <div class="chip"><span class="dot"></span><div><div class="t">Prediksi DFT</div><div class="v">YES · 89,6%</div></div></div>
        </section>"""
    if key == "07":
        return f"""
        <section class="scene cta" data-key="{key}">
          <div class="kicker anim" style="margin-bottom:8px;">SCAN QR</div>
          <h1 class="anim">Akses<br><em>mini project.</em></h1>
          <div class="qr anim"><img src="qr_app.png"></div>
          <div class="url anim">{APP_URL}</div>
          <div class="who anim"><b>{STUDENT_NAME}</b> · {STUDENT_NRP}<br>{PROGRAM} · {INSTITUTION}</div>
        </section>"""
    return ""


def build_html(timeline: dict, demo: Path) -> Path:
    scenes_html = "\n".join(scene_markup(s, i, demo) for i, s in enumerate(timeline["scenes"], start=1))
    payload = json.dumps(timeline, ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<style>{bp.CSS}</style></head>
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
function start() {{ started = performance.now(); requestAnimationFrame(tick); }}
function tick(now) {{
  const t = (now - started) / 1000;
  progress.style.width = Math.min(100, (t / TIMELINE.total) * 100) + '%';
  TIMELINE.scenes.forEach((s, i) => {{
    const el = scenes[i];
    const on = t >= s.start && t < s.end;
    el.classList.toggle('active', on);
    if (on && s.key === '04') {{
      const counter = el.querySelector('[data-count]');
      if (counter) {{
        const p = Math.min(1, Math.max(0, (t - s.start - 0.3) / 1.6));
        counter.textContent = fmtCount(Math.round(25000 * (1 - Math.pow(1 - p, 3))));
      }}
    }}
    if (on && s.key === '05') {{
      const p = Math.min(1, Math.max(0, (t - s.start - 0.3) / 1.3));
      const eased = 1 - Math.pow(1 - p, 3);
      el.querySelectorAll('[data-w]').forEach(bar => {{ bar.style.width = (parseFloat(bar.dataset.w) * eased) + '%'; }});
      el.querySelectorAll('[data-num]').forEach(num => {{ num.textContent = (parseFloat(num.dataset.num) * eased).toFixed(1).replace('.', ',') + '%'; }});
    }}
    if (s.key === '06') {{
      if (on && !demoPlayed) {{ demoPlayed = true; demo.playbackRate = {DEMO_RATE}; demo.currentTime = 0; demo.play().catch(() => {{}}); }}
      if (!on && demoPlayed) {{ demo.pause(); }}
    }}
  }});
  const cap = TIMELINE.captions.find(c => t >= c.start && t < c.end);
  if (cap && caption.dataset.text !== cap.text) {{
    caption.dataset.text = cap.text;
    caption.innerHTML = '<span>' + cap.text + '</span>';
  }}
  if (t < TIMELINE.total + 1) requestAnimationFrame(tick);
}}
window.start = start;
</script>
</body></html>"""
    path = ASSETS / "promo_vo.html"
    path.write_text(html, encoding="utf-8")
    return path


async def record(html_path: Path, timeline: dict) -> dict:
    import asyncio
    import time

    from playwright.async_api import async_playwright

    wall = time.monotonic()
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        context = await browser.new_context(
            viewport={"width": 1080, "height": 1920},
            record_video_dir=str(BUILD / "raw"),
            record_video_size={"width": 1080, "height": 1920},
        )
        page = await context.new_page()
        await page.goto(html_path.as_uri(), wait_until="networkidle")
        await page.wait_for_timeout(1200)
        await page.evaluate("() => document.fonts.ready.then(() => true)")
        preroll = time.monotonic() - wall
        await page.evaluate("window.start()")
        await page.wait_for_timeout(int((timeline["total"] + 0.6) * 1000))
        video = page.video
        await context.close()
        await browser.close()
        raw = await video.path()
        target = BUILD / "promo_vo_raw.webm"
        target.write_bytes(Path(raw).read_bytes())
        return {"path": target, "preroll": preroll}


def mux(raw: Path, preroll: float, audio: Path, total: float) -> None:
    run(
        [
            "ffmpeg", "-y", "-ss", f"{max(0.0, preroll - 0.05):.3f}", "-i", str(raw),
            "-i", str(audio), "-t", f"{total:.3f}",
            "-vf", "fps=30,scale=1080:1920:flags=lanczos,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-shortest", str(FINAL),
        ]
    )
    print(f"[video] {FINAL} · {bp.ffprobe_duration(FINAL):.1f}s")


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


def main() -> None:
    import asyncio

    timeline = build_timeline()
    print(f"[timeline] total {timeline['total']:.1f}s")
    demo = prepare_demo(timeline["scenes"][5]["end"] - timeline["scenes"][5]["start"])
    audio = build_audio(timeline)
    html = build_html(timeline, demo)
    rec = asyncio.run(record(html, timeline))
    mux(rec["path"], rec["preroll"], audio, timeline["total"])
    write_srt(timeline)
    run(["ffmpeg", "-y", "-ss", "1.2", "-i", str(FINAL), "-frames:v", "1", str(THUMB)])
    print(f"[thumb] {THUMB}")


if __name__ == "__main__":
    main()
