"""Run against a local uvicorn server. Install playwright and Chromium first."""
import os
from playwright.sync_api import sync_playwright,expect
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path=os.getenv("CHROMIUM_PATH") or None,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1440,"height":1000},accept_downloads=True)
    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
    page.goto(os.getenv("FRAUDLENS_URL","http://127.0.0.1:8765"))
    expect(page.locator("#report")).to_be_visible(timeout=15000)
    expect(page.locator("#metrics")).to_contain_text("Risk score")
    expect(page.locator("#graph svg")).to_be_visible()
    page.screenshot(path="/tmp/fraudlens-desktop.png",full_page=True)
    with page.expect_download() as d: page.locator("#export").click()
    assert d.value.suggested_filename.endswith("-investigation.json")
    page.locator("#search").fill("T005000");page.locator("#searchform button").click()
    expect(page.locator(".queue-item")).to_have_count(1)
    page.locator(".queue-item").click()
    expect(page.locator("#status")).to_contain_text("Investigation complete")
    page.locator("#retrieval").select_option("semantic");page.locator("#run").click()
    expect(page.locator("#policyMethod")).to_have_text("semantic")
    page.locator("#tx").fill("missing");page.locator("#run").click()
    expect(page.locator("#status")).to_have_text("Unknown transaction ID")
    expect(page.locator("#report")).to_be_hidden()
    page.locator("[data-tab=bench]").click()
    expect(page.locator("#benchContent")).to_contain_text("Model comparison")
    page.screenshot(path="/tmp/fraudlens-bench.png",full_page=True)
    page.locator("[data-tab=cases]").click()
    page.locator("#tx").fill("T005000");page.locator("#run").click()
    expect(page.locator("#report")).to_be_visible()
    page.set_viewport_size({"width":390,"height":844});page.screenshot(path="/tmp/fraudlens-mobile.png",full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"),"Mobile horizontal overflow"
    assert not errors,errors
    print("Browser smoke passed: initial report, graph, export, queue search, selection, retrieval change, error handling, benchmarks, mobile layout, no JS errors.")
    browser.close()
