"""Shared Streamlit UI helpers."""
from __future__ import annotations

import streamlit as st

from .config import (
    ASSIGNMENT_CODE,
    COURSE,
    INSTITUTION,
    LECTURER_NAME,
    LECTURER_NIP,
    PROGRAM,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    STUDENT_NAME,
    STUDENT_NRP,
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Sora:wght@500;600;700;800&display=swap');

:root {
  --navy: #0b1f33;
  --ink: #12263a;
  --muted: #5b6b7c;
  --line: #dbe5ef;
  --teal: #0f8b8d;
  --amber: #e9b44c;
  --coral: #e76f51;
  --sky: #eaf4fb;
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
}

.stApp {
  background:
    radial-gradient(circle at 8% 0%, rgba(15,139,141,0.10), transparent 30rem),
    radial-gradient(circle at 92% 4%, rgba(233,180,76,0.12), transparent 26rem),
    linear-gradient(180deg, #f8fbfe 0%, #ffffff 42%, #f7fafc 100%);
}

.block-container {
  max-width: 1180px;
  padding-top: 1.4rem;
  padding-bottom: 2.4rem;
}

h1, h2, h3 {
  font-family: 'Sora', sans-serif;
  color: var(--ink);
  letter-spacing: -0.02em;
}

p, li, label, .stMarkdown {
  color: #2b3a4a;
}

.hero {
  position: relative;
  overflow: hidden;
  border: 1px solid rgba(255,255,255,0.55);
  border-radius: 26px;
  padding: 2.2rem 2.3rem 2.0rem;
  background:
    radial-gradient(circle at 86% 18%, rgba(233,180,76,0.35), transparent 17rem),
    linear-gradient(135deg, #0b1f33 0%, #123c56 52%, #0f6b6d 100%);
  box-shadow: 0 24px 60px rgba(11,31,51,0.22);
  color: white;
  margin-bottom: 1.2rem;
}
.hero:after {
  content: "";
  position: absolute;
  right: -4rem;
  bottom: -6rem;
  width: 22rem;
  height: 22rem;
  border: 1px solid rgba(255,255,255,0.18);
  border-radius: 50%;
}
.hero .eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #9fe3df;
  font-weight: 700;
  margin-bottom: 0.7rem;
}
.hero h1 {
  color: white;
  font-size: clamp(1.8rem, 4vw, 3.2rem);
  line-height: 1.08;
  margin: 0 0 0.6rem;
}
.hero p {
  color: #d6e7f2;
  font-size: 1.02rem;
  line-height: 1.6;
  max-width: 58rem;
  margin-bottom: 1.0rem;
}
.badge-row { display: flex; flex-wrap: wrap; gap: 0.45rem; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.34rem 0.7rem;
  border: 1px solid rgba(255,255,255,0.24);
  border-radius: 999px;
  color: #eaf6ff;
  background: rgba(255,255,255,0.08);
  font-size: 0.76rem;
  font-weight: 600;
  backdrop-filter: blur(6px);
}

.section-kicker {
  color: var(--teal);
  font-size: 0.72rem;
  font-weight: 800;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-bottom: 0.2rem;
}
.section-title {
  font-family: 'Sora', sans-serif;
  color: var(--ink);
  font-size: 1.45rem;
  font-weight: 700;
  margin: 0 0 0.25rem;
}
.section-sub {
  color: var(--muted);
  font-size: 0.94rem;
  margin-bottom: 1rem;
}

.metric-card {
  background: rgba(255,255,255,0.86);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1rem 1.05rem;
  box-shadow: 0 8px 24px rgba(18,38,58,0.05);
  min-height: 108px;
}
.metric-card .label {
  color: var(--muted);
  font-size: 0.76rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.metric-card .value {
  font-family: 'Sora', sans-serif;
  color: var(--ink);
  font-size: 1.55rem;
  font-weight: 700;
  line-height: 1.15;
  margin: 0.35rem 0 0.2rem;
  white-space: nowrap;
}
.metric-card .note {
  color: var(--muted);
  font-size: 0.78rem;
}

.glass-card {
  background: rgba(255,255,255,0.82);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1.05rem 1.15rem;
  box-shadow: 0 8px 24px rgba(18,38,58,0.045);
  height: 100%;
}
.glass-card h4 {
  font-family: 'Sora', sans-serif;
  color: var(--ink);
  margin: 0 0 0.3rem;
  font-size: 1.0rem;
}
.glass-card p { color: var(--muted); font-size: 0.88rem; margin: 0; line-height: 1.55; }

.pipeline {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 0.55rem;
  margin: 0.6rem 0 1.2rem;
}
.pipeline .step {
  background: white;
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.8rem 0.65rem;
  text-align: center;
  box-shadow: 0 4px 14px rgba(18,38,58,0.04);
}
.pipeline .step .num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 1.55rem;
  height: 1.55rem;
  border-radius: 999px;
  background: var(--sky);
  color: var(--teal);
  font-weight: 800;
  font-size: 0.76rem;
  margin-bottom: 0.35rem;
}
.pipeline .step .name { font-size: 0.78rem; font-weight: 700; color: var(--ink); line-height: 1.25; }

.result-pill {
  display: inline-block;
  padding: 0.3rem 0.65rem;
  border-radius: 999px;
  background: #e8f7f4;
  color: #0b6b63;
  font-size: 0.78rem;
  font-weight: 700;
  border: 1px solid #bfe9e2;
}
.warn-pill {
  display: inline-block;
  padding: 0.3rem 0.65rem;
  border-radius: 999px;
  background: #fff6e4;
  color: #8a5a00;
  font-size: 0.78rem;
  font-weight: 700;
  border: 1px solid #f2d79a;
}

.footer {
  margin-top: 2.2rem;
  padding-top: 1.0rem;
  border-top: 1px solid var(--line);
  color: #6b7c8f;
  font-size: 0.8rem;
  line-height: 1.7;
}
.footer b { color: #32485d; }

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0b1f33 0%, #123c56 100%);
}
section[data-testid="stSidebar"] * { color: #eaf6ff; }
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stRadio label { color: #cfe6f5; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.14); }
[data-testid="stSidebarNav"] { display: none; }
div[data-testid="stToolbar"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }

.stButton > button {
  border-radius: 12px;
  border: 1px solid #cfe0ee;
  font-weight: 700;
}
.stDownloadButton > button {
  border-radius: 12px;
  font-weight: 700;
}
div[data-testid="stMetric"] {
  background: white;
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 0.7rem 0.85rem;
}
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; }
.stTabs [data-baseweb="tab"] {
  border-radius: 10px;
  padding: 0.45rem 0.8rem;
  background: #f1f6fa;
}
.stTabs [aria-selected="true"] {
  background: #0f8b8d !important;
  color: white !important;
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_nav() -> None:
    """Render the shared sidebar navigation on every page."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem;">
              <div style="font-family:Sora,sans-serif;font-size:1.05rem;font-weight:800;letter-spacing:-0.02em;">DFT vs DWT</div>
              <div style="font-size:0.76rem;color:#9fc4d8;line-height:1.5;margin-top:0.25rem;">
                Pengenalan kata pendek<br>Speech Commands · Random Forest
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link("app.py", label="Beranda", icon="🏠")
        st.page_link("pages/1_Prediksi.py", label="Prediksi", icon="🎙️")
        st.page_link("pages/2_Perbandingan.py", label="Perbandingan", icon="📊")
        st.page_link("pages/3_Eksperimen.py", label="Eksperimen", icon="🧪")
        st.page_link("pages/4_Riwayat.py", label="Riwayat", icon="🕘")
        st.page_link("pages/5_Metodologi.py", label="Metodologi", icon="🧮")
        st.markdown("---")
        st.caption(f"{STUDENT_NAME} · {STUDENT_NRP}")
        st.caption(f"{COURSE} · {PROGRAM}")



def hero(title: str = PROJECT_TITLE, subtitle: str = PROJECT_SUBTITLE, badges: list[str] | None = None) -> None:
    badges = badges or [
        ASSIGNMENT_CODE,
        COURSE,
        PROGRAM,
        "Speech Commands",
        "DFT/FFT + DWT + Random Forest",
    ]
    badge_html = "".join(f'<span class="badge">{badge}</span>' for badge in badges)
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{INSTITUTION} · {ASSIGNMENT_CODE}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
          <div class="badge-row">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "", kicker: str = "") -> None:
    kicker_html = f'<div class="section-kicker">{kicker}</div>' if kicker else ""
    sub_html = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'{kicker_html}<div class="section-title">{title}</div>{sub_html}', unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="label">{label}</div>
          <div class="value">{value}</div>
          <div class="note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_card(title: str, body: str) -> None:
    st.markdown(
        f'<div class="glass-card"><h4>{title}</h4><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def pipeline() -> None:
    steps = [
        ("01", "Upload audio"),
        ("02", "Preprocessing"),
        ("03", "DFT & DWT"),
        ("04", "Random Forest"),
        ("05", "Prediksi"),
        ("06", "Laporan"),
    ]
    html = "".join(
        f'<div class="step"><div class="num">{num}</div><div class="name">{name}</div></div>'
        for num, name in steps
    )
    st.markdown(f'<div class="pipeline">{html}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        f"""
        <div class="footer">
          <b>{STUDENT_NAME}</b> · NRP {STUDENT_NRP} · {PROGRAM} · {INSTITUTION}<br>
          Dosen pengampu: <b>{LECTURER_NAME}</b> · NIP {LECTURER_NIP}<br>
          {COURSE} · {ASSIGNMENT_CODE} · Proyek ini merupakan prototipe akademik, bukan sertifikasi alat industri.
        </div>
        """,
        unsafe_allow_html=True,
    )
