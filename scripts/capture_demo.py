"""Capture the actual local app, using a synthetic quick-training workspace."""
import json
from pathlib import Path
from urllib.request import urlopen
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "media"
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:8000"
with urlopen(URL + "/health", timeout=20) as response:
    health = json.load(response)
assert health["status"] == "ok"
assert all("synthetic" in str(source).lower() or "mock" in str(source).lower()
           for source in health["models"].values()), health

with sync_playwright() as p:
    browser = p.chromium.launch()
    context = browser.new_context(viewport={"width": 1440, "height": 900},
                                  record_video_dir=str(OUT / "_recording"),
                                  record_video_size={"width": 1440, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(URL, wait_until="networkidle", timeout=60000)
    assert page.title().startswith("Global PropPredict")
    page.locator("#api-banner").wait_for(state="hidden", timeout=15000)
    page.screenshot(path=str(OUT / "dashboard.png"), animations="disabled", full_page=True)
    page.wait_for_timeout(1800)
    page.locator("#listing_price").fill("10000000")
    page.locator("#age_years").fill("19")
    page.locator("button[onclick='nextStep(2)']").click()
    page.locator("#city_state").fill("Chennai")
    page.locator("#run-model-btn").click()
    page.locator("#results").wait_for(state="visible", timeout=60000)
    page.wait_for_timeout(1800)
    assert "₹" in page.locator("#final-price").inner_text()
    assert not errors, errors
    page.screenshot(path=str(OUT / "prediction.png"), animations="disabled", full_page=True)
    page.wait_for_timeout(2500)
    video = page.video
    context.close()
    video.save_as(str(OUT / "demo.webm"))
    browser.close()
