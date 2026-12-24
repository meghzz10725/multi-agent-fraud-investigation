"""Local UI integration smoke with deliberately mocked LLM and benchmark data.

Requires Playwright and Chromium. Run uvicorn before this script.
Does not use a provider key, spend quota, or write benchmark artifacts.
"""
import json
import os
from urllib.parse import parse_qs, urlparse
from playwright.sync_api import sync_playwright, expect

url = os.getenv("FRAUDLENS_URL", "http://127.0.0.1:8765")
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=os.getenv("CHROMIUM_PATH") or None, args=["--no-sandbox"])
    page = browser.new_page(viewport={"width":1440,"height":1000}, accept_downloads=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    def health(route):
        response=route.fetch()
        route.fulfill(json={**response.json(),"llm_enabled":True})
    page.route("**/health", health)
    live_calls=[]
    def live(route):
        assert route.request.headers.get("x-demo-token") == "test-only-"+"a"*40
        parsed=urlparse(route.request.url)
        context={"tx_id":parsed.path.split("/")[-2],"mode":parse_qs(parsed.query)["mode"][0],
                 "retrieval":parse_qs(parsed.query)["retrieval"][0],"model_requested":"stub"}
        live_calls.append(context)
        row={"selection":{"valid":True},"tool_calls":["read_risk"],"token_usage":{"total_tokens":100}}
        route.fulfill(json={"context":context,"selection":{"valid":True},"output_mode":"model_selected",
                            "citation_check":{"cited":["E-RISK"],"missing":[],"unknown":[]},
                            "grounded_notes":[{"claim_id":"E-RISK:score","text":"Simulated evidence note."}],
                            "multi_agent_notes":{"risk_note":row}})
    page.route("**/investigations/*/llm?*", live)
    def bench(route):
        response=route.fetch()
        stats={"successes":1,"grounded_selections":1,"planned":1,"rate_limited_attempts":0}
        data={"model_requested":"stub","status":"completed","cases":1,"config":{"min_request_interval_s":21},
              "mode_summary":{"single":stats,"multi":stats},
              "runs":[{"mode":m,"ok":True,"tokens":{"total_tokens":100+i*20},"latency_ms":1000,
                       "citation_coverage":1,"required_tool_coverage":1} for i,m in enumerate(("single","multi"))]}
        route.fulfill(json={**response.json(),"llm":data})
    page.route("**/benchmarks", bench)
    page.goto(url)
    expect(page.locator("#report")).to_be_visible(timeout=15000)
    page.locator("#tx").fill("T005000")
    page.locator("#retrieval").select_option("semantic")
    page.locator("#run").click()
    expect(page.locator("#policyMethod")).to_have_text("semantic")
    # Edit dropdown without refreshing report: live must still use displayed evidence.
    page.locator("#retrieval").select_option("lexical")
    page.locator("#llmToken").fill("test-only-"+"a"*40)
    page.locator("#llm").click()
    expect(page.locator("#llmnotes")).to_contain_text("Validated LLM evidence selection")
    assert live_calls == [{"tx_id":"T005000","mode":"multi","retrieval":"semantic","model_requested":"stub"}], live_calls
    with page.expect_download() as d:
        page.locator("#export").click()
    exported=json.loads(d.value.path().read_text())
    assert exported["live_llm"]["context"]["retrieval"]=="semantic"
    page.locator("#tx").fill("T005001")
    page.locator("#run").click()
    expect(page.locator("#status")).to_contain_text("Investigation complete")
    expect(page.locator("#llmnotes")).to_be_empty()
    page.locator("[data-tab=bench]").click()
    expect(page.locator(".live-benchmark")).to_contain_text("Live LLM comparison")
    expect(page.locator(".live-benchmark")).to_contain_text("120")
    page.set_viewport_size({"width":390,"height":844})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"),"Mobile horizontal overflow"
    assert not errors,errors
    print("Mocked browser integration passed: retrieval consistency, formatted live report, export, case reset, benchmark, mobile layout.")
    browser.close()
