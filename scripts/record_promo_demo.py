#!/usr/bin/env python
"""Record a vertical (9:16) demo of the dashboard for the promo video."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "promo"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://localhost:8501"
VARIANT = os.environ.get("PROMO_DEMO", "long")
SUFFIX = "_short" if VARIANT == "short" else ""
SHOW_CHART = VARIANT != "short"


async def main() -> None:
    started = time.monotonic()
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(
            viewport={"width": 1080, "height": 1920},
            record_video_dir=str(OUT / "raw"),
            record_video_size={"width": 1080, "height": 1920},
            locale="id-ID",
        )
        page = await context.new_page()

        await page.goto(f"{BASE}/Prediksi", wait_until="networkidle")
        await page.wait_for_selector("text=Prediksi Kata Pendek", timeout=60000)
        await page.wait_for_timeout(2000)
        await page.add_style_tag(content="[data-testid='stHeader']{display:none!important}")
        collapse = page.locator('[data-testid="stSidebarCollapseButton"]')
        if await collapse.count():
            await collapse.first.click()
            await page.wait_for_timeout(1200)
        await page.wait_for_timeout(2000)
        await page.screenshot(path=str(OUT / "app_vertical.png"))

        (OUT / f"demo_meta{SUFFIX}.json").write_text(
            json.dumps({"trim": round(max(0.0, time.monotonic() - started - 0.6), 3)}),
            encoding="utf-8",
        )

        combo = page.locator('[data-testid="stSelectbox"] input[role="combobox"]').first
        await combo.click()
        await page.wait_for_timeout(1000)
        await page.locator('[role="option"]').filter(has_text="yes").first.click()
        await page.wait_for_timeout(6000)

        # Show the metrics and the prediction card.
        await page.mouse.move(540, 1200)
        await page.mouse.wheel(0, 520)
        await page.wait_for_timeout(2500)
        await page.screenshot(path=str(OUT / "app_vertical_result.png"))

        # Optional signal-analysis tab for the long cut.
        if SHOW_CHART:
            tab = page.get_by_role("tab", name="Analisis sinyal")
            if await tab.count():
                await tab.first.click()
                await page.wait_for_timeout(2500)
                await page.mouse.wheel(0, 620)
                await page.wait_for_timeout(3500)

        video = page.video
        await context.close()
        await browser.close()

        raw = await video.path()
        target = OUT / f"demo_vertical{SUFFIX}.webm"
        shutil.copyfile(raw, target)
        print(f"[promo-demo] -> {target}")


if __name__ == "__main__":
    asyncio.run(main())
