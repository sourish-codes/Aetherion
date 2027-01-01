"""Final browser smoke verification of the actual local GPU web application."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from urllib.request import urlopen

url=f"http://127.0.0.1:{int(os.environ.get('AETHERION_PORT','8012'))}/"
report=json.loads(urlopen(url+"api/repeatability",timeout=10).read())
assert report["verified"] and len(report["experiments"])==30
assert sum(len(x["runs"]) for x in report["experiments"])==90
with sync_playwright() as p:
    browser=p.chromium.launch(channel="chrome",headless=True)
    page=browser.new_page(viewport={"width":1440,"height":900},reduced_motion="reduce")
    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
    page.goto(url+"#home");expect(page.locator(".header-cta")).to_have_text("Launch studio ↗")
    expect(page.locator(".mini-measures>div").first).to_be_visible()
    for selector,prop,want in [
        (".site-footer","backgroundColor","rgb(21, 21, 21)"),
        (".footer-wordmark","color","rgb(36, 36, 36)"),
        (".header-cta","backgroundColor","rgb(240, 137, 66)"),
        (".code-icon","backgroundColor","rgb(244, 198, 79)")]:
        assert page.locator(selector).evaluate("(e,prop)=>getComputedStyle(e)[prop]",prop)==want
    assert "RTX 3050" not in page.locator("header").inner_text()
    routes=["home"]+["workspace/"+r["lab"] for r in report["experiments"] if r["size"]=="medium"]+["evaluation","architecture","documentation"]
    for route in routes:
        page.goto(url+"#"+route)
        expect(page.locator("h1")).to_have_count(1)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),route
        if route!="home":assert not page.locator(".header-cta").is_visible()
    page.goto(url+"#workspace/launch")
    page.select_option("#size","small");page.fill("#repeats","5")
    with page.expect_response(lambda r:r.url.endswith("/api/run")) as response:
        page.click("#run")
    assert response.value.ok and response.value.json()["verified"]
    expect(page.locator("#run")).to_be_enabled()
    expect(page.locator("#size")).to_have_value("small")
    assert page.locator(".occupancy tbody tr").count()==4
    page.goto(url+"#evaluation")
    expect(page.locator("#suite-export")).to_be_visible()
    expect(page.locator("#history-select")).to_be_visible()
    with page.expect_download() as result:page.locator("#suite-export").click()
    assert result.value.suggested_filename=="aetherion-repeatability.json"
    page.set_viewport_size({"width":390,"height":844})
    for route in ["home","workspace/launch","evaluation","architecture","documentation"]:
        page.goto(url+"#"+route)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),route
    assert not errors,errors
    page.goto(url+"#home")
    Path("runtime").mkdir(exist_ok=True)
    page.locator(".site-footer").screenshot(path="runtime/final-mobile-footer.png")
    print("PASS: 19 route/viewport checks, real CUDA launch tuning, report download, neutral footer, approved palette, no JS errors.")
    browser.close()
