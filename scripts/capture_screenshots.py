#!/usr/bin/env python
"""Capture dashboard screenshots for the report, poster, and video."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "screenshots"
BASE = "http://localhost:8501"
VIEWPORT = {"width": 1600, "height": 1000}


async def shot(page, stem: str) -> None:
    """Save a full-page shot and a sidebar-free main-content shot."""
    await page.screenshot(path=str(OUT / f"{stem}.png"), full_page=True)
    main = page.locator('[data-testid="stMain"]')
    if await main.count():
        await main.first.screenshot(path=str(OUT / f"main_{stem}.png"))


async def wait_ready(page) -> None:
    await page.wait_for_load_state("networkidle")
    await page.wait_for_timeout(2500)


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        context = await browser.new_context(
            viewport=VIEWPORT,
            device_scale_factor=1.5,
            locale="id-ID",
        )
        page = await context.new_page()

        # Home
        await page.goto(BASE, wait_until="networkidle")
        await wait_ready(page)
        await shot(page, "01_beranda")

        # Prediction page with a demo clip selected
        await page.goto(f"{BASE}/Prediksi", wait_until="networkidle")
        await wait_ready(page)
        combo = page.locator('[data-testid="stSelectbox"] input[role="combobox"]').first
        await combo.click()
        await page.wait_for_timeout(700)
        await page.locator('[role="option"]').filter(has_text="yes").first.click()
        await page.wait_for_timeout(6500)
        await shot(page, "02_prediksi")

        # Comparison
        await page.goto(f"{BASE}/Perbandingan", wait_until="networkidle")
        await wait_ready(page)
        await shot(page, "03_perbandingan")

        # Experiments
        await page.goto(f"{BASE}/Eksperimen", wait_until="networkidle")
        await wait_ready(page)
        await shot(page, "04_eksperimen")

        # Methodology
        await page.goto(f"{BASE}/Metodologi", wait_until="networkidle")
        await wait_ready(page)
        await shot(page, "05_metodologi")

        await browser.close()

    print(f"[screenshots] -> {OUT}")
    for path in sorted(OUT.glob("*.png")):
        print(f"  {path.name}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    asyncio.run(main())
