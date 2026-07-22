from playwright.sync_api import sync_playwright

URL = "http://localhost:8765/templates/index.html"

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1440, "height": 900})
    page.goto(URL, wait_until="networkidle")
    page.wait_for_timeout(1500)
    page.screenshot(path="F:/揭榜挂帅/webapp/shot_detect.png")
    print("detect tab captured")

    # camera tab
    page.locator("nav.tabs button").nth(1).click()
    page.wait_for_timeout(800)
    page.screenshot(path="F:/揭榜挂帅/webapp/shot_camera.png")
    print("camera tab captured")

    # video tab
    page.locator("nav.tabs button").nth(2).click()
    page.wait_for_timeout(800)
    page.screenshot(path="F:/揭榜挂帅/webapp/shot_video.png")
    print("video tab captured")

    # train tab
    page.locator("nav.tabs button").nth(3).click()
    page.wait_for_timeout(800)
    page.screenshot(path="F:/揭榜挂帅/webapp/shot_train.png")
    print("train tab captured")

    browser.close()
