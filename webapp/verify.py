"""
Programmatic visual verification of the webapp UI.
Cannot rely on viewing screenshots, so we extract DOM/style facts.
Focuses on: (1) camera source selector + OpenMV URL input, (2) training
page dataset summary / file table / runs list, plus global layout & errors.
"""
from playwright.sync_api import sync_playwright
import json

URL = "http://localhost:5000/"

def main():
    report = {"console_errors": [], "page_errors": [], "tabs": {}, "checks": {}}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: report["console_errors"].append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: report["page_errors"].append(str(e)))

        page.goto(URL, wait_until="networkidle")
        page.wait_for_timeout(800)

        # Global layout facts
        layout = page.evaluate("""() => {
            const body = getComputedStyle(document.body);
            const sidebar = document.querySelector('.sidebar');
            const main = document.querySelector('.main');
            return {
                body_bg: body.backgroundColor,
                sidebar_w: sidebar.getBoundingClientRect().width,
                has_horizontal_overflow: document.documentElement.scrollWidth > window.innerWidth
            };
        }""")
        report["layout"] = layout

        # Model status dots
        report["model_dots"] = page.evaluate("""() => ({
            tddnet: document.getElementById('dotTddnet').className,
            tlcnet: document.getElementById('dotTlcnet').className
        })""")

        # ---- Camera tab: source selector + OpenMV URL input ----
        page.click('.nav-item[data-tab="camera"]')
        page.wait_for_timeout(500)
        cam = page.evaluate("""() => {
            const sel = document.getElementById('cameraSource');
            const optCount = sel ? sel.options.length : 0;
            const openmv = document.getElementById('openmvUrl');
            const interval = document.getElementById('cameraInterval');
            return {
                sourceSelectExists: !!sel,
                sourceOptions: optCount,
                openmvInputExists: !!openmv,
                openmvVisible: openmv ? getComputedStyle(openmv.closest('.source-group') || openmv).display !== 'none' : false,
                intervalSelectExists: !!interval,
            };
        }""")
        report["checks"]["camera"] = cam

        # ---- Training tab: dataset inspect + runs list ----
        page.click('.nav-item[data-tab="train"]')
        page.wait_for_timeout(500)

        # Populate dataset selector, then inspect
        page.evaluate("""() => {
            const ds = document.getElementById('trainDataset');
            if (ds && ds.options.length) { ds.selectedIndex = 0; ds.dispatchEvent(new Event('change')); }
        }""")
        page.wait_for_timeout(400)
        # click inspect button if present
        try:
            page.click('#inspectDatasetBtn', timeout=3000)
        except Exception:
            pass
        page.wait_for_timeout(1500)

        train = page.evaluate("""() => {
            const sum = document.getElementById('datasetSummary');
            const sumVisible = sum ? getComputedStyle(sum).display !== 'none' : false;
            const stats = sum ? sum.querySelectorAll('.stat-card').length : 0;
            const table = document.getElementById('dsFileTable');
            const rows = table ? table.querySelectorAll('tr').length : 0;
            const runs = document.getElementById('trainRunsList');
            const runItems = runs ? runs.querySelectorAll('.run-item').length : 0;
            const lossCanvas = document.getElementById('lossCanvas');
            return {
                summaryVisible: sumVisible,
                statCards: stats,
                fileTableRows: rows,
                runItems: runItems,
                lossCanvas: !!lossCanvas,
                classDistRows: document.querySelectorAll('.class-dist-row').length,
            };
        }""")
        report["checks"]["train"] = train

        # Screenshots for the user
        for t in ["detect", "camera", "video", "train"]:
            page.click(f'.nav-item[data-tab="{t}"]')
            page.wait_for_timeout(600)
            page.screenshot(path=f"F:/揭榜挂帅/webapp/verify_{t}.png")

        browser.close()

    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
