# -*- coding: utf-8 -*-
"""用 Edge 无头模式截取前端演示图。"""
import os
import sys

from playwright.sync_api import sync_playwright

OUT = r"C:\vlmdisaster\v2交付\演示\截图"
os.makedirs(OUT, exist_ok=True)
VAL_IMG = r"C:\vlmdisaster\datasets\06_radar_precipitation\flood\images_notitle\gpm_20260809_3024_1152.png"

with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1440, "height": 1000})
    pg.goto("http://127.0.0.1:8078/", wait_until="networkidle", timeout=60000)
    pg.wait_for_selector(".el", timeout=60000)
    pg.wait_for_timeout(500)
    pg.screenshot(path=os.path.join(OUT, "01_首页.png"))

    # 切到“雷达降水”标签
    tabs = pg.locator(".tab")
    for i in range(tabs.count()):
        t = tabs.nth(i)
        if "雷达" in (t.inner_text() or ""):
            t.click()
            break
    pg.wait_for_timeout(500)
    pg.fill("#q", "gpm_nt")
    pg.wait_for_timeout(800)
    card = pg.locator(".el").first
    card.click()
    pg.wait_for_timeout(500)
    pg.screenshot(path=os.path.join(OUT, "02_选择元素.png"))

    pg.set_input_files("#file", VAL_IMG)
    pg.wait_for_timeout(500)
    pg.click("#go")

    pg.wait_for_function(
        "() => { const t=document.querySelector('#out').innerText; return t.length>30 && !t.includes('尚未运行'); }",
        timeout=600000)
    pg.wait_for_timeout(1200)
    pg.locator("#out").scroll_into_view_if_needed()
    pg.wait_for_timeout(500)
    pg.screenshot(path=os.path.join(OUT, "03_识别结果.png"))
    try:
        pg.get_by_text("原始 JSON").click()
        pg.wait_for_timeout(500)
        pg.locator("#out").scroll_into_view_if_needed()
        pg.screenshot(path=os.path.join(OUT, "04_原始JSON.png"))
    except Exception as e:
        print("json expand skipped:", e)
    print("out text:", pg.locator("#out").inner_text()[:300])
    b.close()
print("saved", OUT)
