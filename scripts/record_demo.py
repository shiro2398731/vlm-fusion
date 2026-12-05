# -*- coding: utf-8 -*-
"""录制一段前端操作视频（Playwright + Edge）。"""
import os

from playwright.sync_api import sync_playwright

OUT = r"C:\vlmdisaster\v2交付\演示"
os.makedirs(OUT, exist_ok=True)
IMG = r"C:\vlmdisaster\datasets\06_radar_precipitation\flood\images_notitle\gpm_20260809_3024_1152.png"

with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    ctx = b.new_context(viewport={"width": 1440, "height": 1000},
                        record_video_dir=OUT, record_video_size={"width": 1440, "height": 1000})
    pg = ctx.new_page()
    pg.goto("http://127.0.0.1:8078/", wait_until="networkidle", timeout=60000)
    pg.wait_for_selector(".el", timeout=60000)
    # 固定滚动条占位与结果区高度，避免结果出现时布局跳动
    pg.add_style_tag(content="html,body{overflow:hidden !important; scrollbar-gutter:stable !important;} #out{min-height:560px !important;}")
    pg.evaluate("window.addEventListener('scroll', () => window.scrollTo(0, 0));")
    pg.wait_for_timeout(1500)

    tabs = pg.locator(".tab")
    for i in range(tabs.count()):
        t = tabs.nth(i)
        if "雷达" in (t.inner_text() or ""):
            t.click()
            break
    pg.wait_for_timeout(1200)
    pg.fill("#q", "gpm_nt")
    pg.wait_for_timeout(1200)
    pg.locator(".el").first.click()
    pg.wait_for_timeout(1200)

    pg.set_input_files("#file", IMG)
    pg.wait_for_timeout(1200)
    pg.click("#go")
    pg.wait_for_function(
        "() => { const t=document.querySelector('#out').innerText; return t.length>30 && !t.includes('尚未运行'); }",
        timeout=600000)
    pg.wait_for_timeout(1000)
    # 保持画面不动：不做自动滚动、不展开 JSON，避免吸顶栏重绘造成闪烁
    video = pg.video
    pg.wait_for_timeout(2500)
    ctx.close()
    path = video.path()
    b.close()
    print("video:", path)
