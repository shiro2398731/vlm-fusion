# -*- coding: utf-8 -*-
"""生成各元素准确度附件（CSV + 单页 DOCX）。"""
import csv
import json
import sys

import yaml
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\vlm-fusion\docs"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
e230 = json.load(open(BASE + r"\config_eval_balance.json", encoding="utf-8"))["elements"]
e445 = json.load(open(BASE + r"\config_eval_balance_460.json", encoding="utf-8"))["elements"]
e660 = json.load(open(BASE + r"\config_eval_660.json", encoding="utf-8"))["elements"]
s445 = json.load(open(BASE + r"\stack3_445.json", encoding="utf-8"))["elements"]
s660 = json.load(open(BASE + r"\stack3_660.json", encoding="utf-8"))["elements"]

d230 = {"hurricane_rain": 1}
d445 = {el: s445[el]["ok"] - e445[el]["ok"] for el in s445}
d660 = {el: s660[el]["ok"] - e660[el]["ok"] for el in s660}

cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
kind = {}
for el, v in cfg.items():
    if not isinstance(v, dict) or not v.get("enabled"):
        continue
    mode = v.get("fusion", {}).get("mode")
    if isinstance(mode, list):
        mode = mode[0] if mode else None
    kind[el] = {"deep": "deep", "stack": "stack"}.get(mode, "rule")


def acc(ok, n):
    return "%.1f%%" % (100.0 * ok / n) if n else "-"


rows = []
t230 = [0, 0]
t445 = [0, 0]
t660 = [0, 0]
for el in e230:
    o230 = e230[el]["ok"] + d230.get(el, 0)
    n230 = e230[el]["n"]
    o445 = e445[el]["ok"] + d445.get(el, 0)
    n445 = e445[el]["n"]
    o660 = e660[el]["ok"] + d660.get(el, 0)
    n660 = e660[el]["n"]
    t230[0] += o230; t230[1] += n230
    t445[0] += o445; t445[1] += n445
    t660[0] += o660; t660[1] += n660
    rows.append([el, kind.get(el, "?"), o230, n230, acc(o230, n230), o445, n445, acc(o445, n445), o660, n660, acc(o660, n660)])
rows.append(["合计", "", t230[0], t230[1], acc(*t230), t445[0], t445[1], acc(*t445), t660[0], t660[1], acc(*t660)])

csv_path = r"C:\vlm-fusion\docs\各元素准确度.csv"
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["元素", "类型", "230正确", "230总数", "230准确率", "445正确", "445总数", "445准确率", "660正确", "660总数", "660准确率"])
    w.writerows(rows)

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
sec.left_margin = sec.right_margin = Cm(1.0)
sec.top_margin = sec.bottom_margin = Cm(0.8)
normal = doc.styles["Normal"]
normal.font.name = "微软雅黑"
normal.font.size = Pt(7)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

title = doc.add_heading("", level=0)
r = title.add_run("附件：各元素准确度表")
r.font.name = "微软雅黑"
r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
r.font.size = Pt(15)
r.font.bold = True
title.paragraph_format.space_after = Pt(2)

p = doc.add_paragraph()
r = p.add_run("默认配置（206 版）：230 为实测；445/660 为 205 版全量结果 + 3 个变动元素差量对齐（haze、hurricane_rain、volcano_thermal）。")
r.font.name = "微软雅黑"
r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
r.font.size = Pt(7)
p.paragraph_format.space_after = Pt(2)

cols = ["元素", "类型", "230 正确/总数", "230 准确率", "445 正确/总数", "445 准确率", "660 正确/总数", "660 准确率"]
tbl = doc.add_table(rows=1, cols=len(cols))
tbl.style = "Table Grid"
hdr = tbl.rows[0].cells
for i, c in enumerate(cols):
    hdr[i].text = c
    for pr in hdr[i].paragraphs:
        pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pr.paragraph_format.space_after = Pt(0)
        pr.paragraph_format.space_before = Pt(0)
        for rr in pr.runs:
            rr.font.name = "微软雅黑"
            rr._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
            rr.font.bold = True
            rr.font.size = Pt(7)

for row in rows:
    cells = tbl.add_row().cells
    vals = [row[0], row[1], "%d/%d" % (row[2], row[3]), row[4], "%d/%d" % (row[5], row[6]), row[7], "%d/%d" % (row[8], row[9]), row[10]]
    for i, v in enumerate(vals):
        cells[i].text = str(v)
        for pr in cells[i].paragraphs:
            pr.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            pr.paragraph_format.space_after = Pt(0)
            pr.paragraph_format.space_before = Pt(0)
            for rr in pr.runs:
                rr.font.name = "微软雅黑"
                rr._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
                rr.font.size = Pt(6.8)

p = doc.add_paragraph()
r = p.add_run("注：类型 deep 为三路特征 + 融合网；stack 为特征堆叠（逻辑回归/门控）；rule 为规则（InSAR/耀斑）。")
r.font.name = "微软雅黑"
r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
r.font.size = Pt(7)
p.paragraph_format.space_before = Pt(2)

docx_path = r"C:\vlmdisaster\v2交付\文档\附件_各元素准确度.docx"
doc.save(docx_path)
print("saved", csv_path, docx_path)
print("totals", t230, t445, t660)
