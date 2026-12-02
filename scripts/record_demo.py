#!/usr/bin/env python
"""Record a short screen-capture demo of the Streamlit dashboard."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "video"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://localhost:8501"


async def reset_sidebar(page) -> None:
    await page.evaluate(
        """() => {
            const sidebar = document.querySelector('[data-testid="stSidebar"]');
            if (sidebar) sidebar.scrollTop = 0;
            const content = sidebar && sidebar.querySelector('[data-testid="stSidebarContent"]');
            if (content) content.scrollTop = 0;
            window.scrollTo(0, 0);
        }"""
    )


async def main() -> None:
    started = time.monotonic()
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir=str(OUT / "raw"),
            record_video_size={"width": 1920, "height": 1080},
            locale="id-ID",
        )
        page = await context.new_page()

        # Prediction page, fully rendered before recording starts.
        await page.goto(f"{BASE}/Prediksi", wait_until="networkidle")
        await page.wait_for_selector("text=Prediksi Kata Pendek", timeout=60000)
        await page.wait_for_timeout(4500)
        await reset_sidebar(page)
        await page.wait_for_timeout(1200)

        # Mark the moment the demo really starts so the build can trim the load.
        (OUT / "demo_meta.json").write_text(
            json.dumps({"trim": round(max(0.0, time.monotonic() - started - 1.0), 3)}),
            encoding="utf-8",
        )

        # Select a demo clip and wait for inference.
        combo = page.locator('[data-testid="stSelectbox"] input[role="combobox"]').first
        await combo.click()
        await page.wait_for_timeout(1200)
        await page.locator('[role="option"]').filter(has_text="yes").first.click()
        await page.wait_for_timeout(7000)

        await page.mouse.move(1150, 700)
        await page.mouse.wheel(0, 520)
        await page.wait_for_timeout(2600)

        # Open the signal-analysis tab.
        tab = page.get_by_role("tab", name="Analisis sinyal")
        if await tab.count():
            await tab.first.click()
            await page.wait_for_timeout(3200)
            await page.mouse.move(1150, 700)
            await page.mouse.wheel(0, 420)
            await page.wait_for_timeout(3200)

        # Comparison page.
        await page.goto(f"{BASE}/Perbandingan", wait_until="networkidle")
        await page.wait_for_selector("text=Tabel metrik", timeout=60000)
        await page.wait_for_timeout(3200)
        await reset_sidebar(page)
        await page.mouse.move(1150, 700)
        await page.mouse.wheel(0, 520)
        await page.wait_for_timeout(3200)
        await page.mouse.wheel(0, 520)
        await page.wait_for_timeout(3200)

        # Experiments page.
        await page.goto(f"{BASE}/Eksperimen", wait_until="networkidle")
        await page.wait_for_selector("text=Distribusi kelas", timeout=60000)
        await page.wait_for_timeout(3000)
        await reset_sidebar(page)
        await page.mouse.move(1150, 700)
        await page.mouse.wheel(0, 420)
        await page.wait_for_timeout(3000)

        # History page.
        await page.goto(f"{BASE}/Riwayat", wait_until="networkidle")
        await page.wait_for_timeout(3200)
        await reset_sidebar(page)
        await page.wait_for_timeout(2500)

        video = page.video
        await context.close()
        await browser.close()

        raw = await video.path()
        target = OUT / "demo_raw.webm"
        shutil.copyfile(raw, target)
        print(f"[demo] recorded -> {target}")


if __name__ == "__main__":
    asyncio.run(main())
