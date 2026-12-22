"""Browser check; point SPX_MONITOR_URL at the offline fixture for network-free QA."""
import json
import os
from pathlib import Path

from PIL import Image, ImageStat
from playwright.sync_api import expect, sync_playwright


def main():
    output = Path(os.environ.get("SPX_MONITOR_SCREENSHOTS", "results/spx_live_monitor"))
    output.mkdir(parents=True, exist_ok=True)
    url = os.environ.get("SPX_MONITOR_URL", "http://spx-monitor:8502")
    checks = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
        for name, viewport in [("desktop", {"width": 1440, "height": 1050}),
                               ("mobile", {"width": 390, "height": 844})]:
            page = browser.new_page(viewport=viewport, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url, wait_until="domcontentloaded")
            page.get_by_role("heading", name="SPX / Tail Monitor").wait_for(timeout=60000)
            page.locator('[data-testid="stDataFrame"]:visible').first.wait_for(timeout=90000)
            assert page.locator('[data-testid="stException"]').count() == 0
            assert not errors, errors
            visible = page.locator('[data-testid="stPlotlyChart"]:visible')
            # The live market may fail the slope screen even when quotes arrived.
            if page.get_by_text("Kwotowania bez wyceny modelowej", exact=False).is_visible():
                assert page.get_by_text("DANE SYNTETYCZNE", exact=False).count() == 0
                page.screenshot(path=str(output / f"{name}-quotes.png"), full_page=True)
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
                page.get_by_role("tab", name="Jakość danych", exact=True).click()
                page.get_by_text("Kontrakty w feedzie:", exact=False).wait_for()
                assert not errors, errors
                checks.append(dict(viewport=name, unranked_quotes=True, overflow=False, js_errors=errors))
                page.close()
                continue
            chart = visible.first
            chart.locator(".heatmaplayer image").first.wait_for()
            page.screenshot(path=str(output / f"{name}.png"), full_page=True)
            chart.screenshot(path=str(output / f"{name}-heatmap.png"))
            stats = ImageStat.Stat(Image.open(output / f"{name}-heatmap.png").convert("RGB"))
            assert max(stats.stddev) > 10, "Blank heatmap"
            pixels = Image.open(output / f"{name}-heatmap.png").convert("RGB")
            colored = sum(1 for r, g, b in pixels.getdata() if (r > g + 15 and r > b + 10)
                          or (g > r + 15 and g > b + 10))
            assert colored > pixels.width * pixels.height * .03, "No colored heatmap cells"
            # Narrow viewports can skip alternating tick labels.
            assert chart.locator(".js-plotly-plot").evaluate(
                "el => el._fullLayout.xaxis.type === 'category' && el.data[0].x.includes('3-3.5')"
            ), "Sigma axis parsed as dates"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2"), "Page overflow"
            page.get_by_role("tab", name="Łańcuch i α", exact=True).click()
            expect(visible).to_have_count(3)
            for i in range(3):
                visible.nth(i).locator("svg .scatterlayer .trace").first.wait_for(state="attached")
            page.screenshot(path=str(output / f"{name}-curves.png"), full_page=True)
            page.get_by_role("tab", name="Jakość danych", exact=True).click()
            page.get_by_text("Kontrakty w feedzie:", exact=False).wait_for()
            page.get_by_role("tab", name="Warianty", exact=True).click()
            page.get_by_text("Porównanie kotwic i alf", exact=True).click()
            comparison = visible
            comparison.locator(".heatmaplayer image").first.wait_for(timeout=60000)
            page.get_by_text("Wspólne kontrakty:", exact=False).wait_for()
            page.screenshot(path=str(output / f"{name}-scenarios.png"), full_page=True)
            comparison.screenshot(path=str(output / f"{name}-scenarios-heatmap.png"))
            assert max(ImageStat.Stat(Image.open(output / f"{name}-scenarios-heatmap.png").convert('RGB')).stddev) > 10
            assert page.locator('[data-testid="stException"]').count() == 0
            assert not errors, errors
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
            checks.append(dict(viewport=name, charts=5, nonblank=True, overflow=False, js_errors=errors))
            page.close()
        browser.close()
    (output / "browser_validation.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
