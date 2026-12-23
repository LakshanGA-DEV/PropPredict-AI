"""Capture the running local app (synthetic models only) for docs/media.

Start the API first, then: python scripts/capture_demo.py [--channel chrome]
"""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "media"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8000"
parser = argparse.ArgumentParser()
parser.add_argument("--channel", help="use an installed browser, e.g. 'chrome'")
args = parser.parse_args()
with urlopen(URL + "/health", timeout=20) as response:
    health = json.load(response)
assert health["status"] == "ok"
assert all("synthetic" in str(source).lower() or "mock" in str(source).lower()
           for source in health["models"].values()), health

with sync_playwright() as p:
    browser = p.chromium.launch(channel=args.channel)
    context = browser.new_context(viewport={"width": 1440, "height": 900},
                                  record_video_dir=str(OUT / "_recording"),
                                  record_video_size={"width": 1440, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(URL, wait_until="networkidle", timeout=60000)
    assert page.title().startswith("Global PropPredict")
    page.locator("#api-banner").wait_for(state="hidden", timeout=15000)
    # A full-page picture resizes the charts; without this they are caught mid-animation.
    page.evaluate("Chart.defaults.animation = false")
    page.wait_for_function('document.querySelector("#live-price").innerText.includes("₹")')
    page.screenshot(path=str(OUT / "dashboard.png"), animations="disabled", full_page=True)
    page.wait_for_timeout(1800)
    page.locator("#listing_price").fill("18500000")
    page.locator("#age_years").fill("19")
    page.locator("button[onclick='nextStep(2)']").click()
    page.locator("#city_state").fill("Mumbai")
    page.locator("#run-model-btn").click()
    page.locator("#results").wait_for(state="visible", timeout=60000)
    page.wait_for_timeout(1800)
    assert "₹" in page.locator("#final-price").inner_text()
    assert not errors, errors
    for field, value in (("inv_cagr", "9"), ("inv_yield", "4"), ("inv_infra", "7")):
        page.locator("#" + field).fill(value)
    page.locator("#btn-investment").click()
    page.wait_for_timeout(2500)
    page.evaluate("scrollTo(0, 0)")
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT / "prediction.png"), animations="disabled", full_page=True)
    video = page.video
    context.close()
    video.save_as(str(OUT / "demo.webm"))
    video.delete()
    browser.close()
