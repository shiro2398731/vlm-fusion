# -*- coding: utf-8 -*-
"""把演示截图收成 docx。"""
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

OUT = r"C:\vlmdisaster\v2交付\演示\前端演示截图.docx"
BASE = r"C:\vlmdisaster\v2交付\演示\截图"

d = Document()
d.add_heading("遥感灾害识别 v2 · 前端演示截图", 0)
d.add_paragraph(
    "演示流程：打开网页 → 选择元素（暴雨 gpm_nt）→ 上传渲染图 → 勾选“启用融合” → 识别。"
    "示例结果：基线判 moderate_rain，融合层纠正为 heavy_rain，来源 deep，强度 70（60–80 档）。")

items = [
    ("01_首页.png", "图 1　演示首页：按采集方式分栏，展示 38 个元素与运行状态"),
    ("02_选择元素.png", "图 2　选择元素并上传渲染图，“启用融合”开关已勾选"),
    ("03_识别结果.png", "图 3　识别结果：等级 heavy_rain，附研判文本与物理量"),
    ("04_原始JSON.png", "图 4　原始 JSON：base_severity=moderate_rain，severity_source=deep，intensity=70"),
]
for fn, cap in items:
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(BASE, fn), width=Cm(16))
    c = d.add_paragraph(cap)
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in c.runs:
        r.font.size = Pt(10)

d.save(OUT)
print("saved", OUT)
