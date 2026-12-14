# -*- coding: utf-8 -*-
"""生成数据集说明附件（CSV + DOCX）。"""
import csv
import json
import os
import re
import sys

import yaml
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
DOC = r"C:\vlm-fusion\docs\采集与渲染原理.md"

# 从采集文档解析 元素 -> 数据源
src = {}
heading = ""
for line in open(DOC, encoding="utf-8"):
    line = line.strip()
    if line.startswith("### "):
        heading = line[4:].strip()
    elif "本仓库元素" in line and "：" in line:
        els = line.split("：", 1)[1]
        for el in re.split(r"[、,，]", els):
            el = el.strip()
            if el:
                src[el] = heading

cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
els = [e for e, v in cfg.items() if isinstance(v, dict) and v.get("enabled")]
els.sort()

rows = []
total_tr = total_va = 0
for el in els:
    tr_p = os.path.join(LF, "train_%s_json.json" % el)
    va_p = os.path.join(LF, "train_%s_json_val.json" % el)
    tr = json.load(open(tr_p, encoding="utf-8")) if os.path.exists(tr_p) else []
    va = json.load(open(va_p, encoding="utf-8")) if os.path.exists(va_p) else []
    total_tr += len(tr); total_va += len(va)
    labels = sorted({r.get("label") for r in tr + va if r.get("label")})
    # 从第一条答案里取物理量与判据
    pq, crit, ans_src = "", "", ""
    for r in tr:
        for c in r.get("conversations", []):
            if c.get("from") != "human":
                m = re.search(r"\{.*\}", c.get("value", ""), re.S)
                if m:
                    try:
                        d = json.loads(m.group(0))
                        pq = str(d.get("physical_quantity", ""))
                        crit = str(d.get("criterion", ""))
                        ans_src = str(d.get("source", ""))
                        break
                    except Exception:
                        pass
        if pq and crit:
            break
    mode = cfg[el].get("fusion", {}).get("mode")
    if isinstance(mode, list):
        mode = mode[0] if mode else None
    kind = {"deep": "deep", "stack": "stack"}.get(mode, "rule")
    rows.append([el, kind, ans_src or src.get(el, "—"), pq or "—", "、".join(labels), len(tr), len(va), crit[:34]])

csv_path = r"C:\vlm-fusion\docs\数据集说明.csv"
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["元素", "类型", "数据源/产品", "物理量", "类别", "训练样本", "验证样本", "判据摘要"])
    w.writerows(rows)
    w.writerow(["合计", "", "", "", "", total_tr, total_va, ""])

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
sec.left_margin = sec.right_margin = Cm(1.0)
sec.top_margin = sec.bottom_margin = Cm(0.8)
normal = doc.styles["Normal"]
normal.font.name = "微软雅黑"
normal.font.size = Pt(7.5)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

t = doc.add_heading("", level=0)
r = t.add_run("附件：数据集说明")
r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑"); r.font.size = Pt(16); r.font.bold = True
t.paragraph_format.space_after = Pt(2)

p = doc.add_paragraph()
r = p.add_run("共 %d 个元素，训练 %d 张、验证 %d 张；按元素渲染指数图，标签由物理指数阈值生成。" % (len(els), total_tr, total_va))
r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑"); r.font.size = Pt(8)
p.paragraph_format.space_after = Pt(2)

cols = ["元素", "类型", "数据源/产品", "物理量", "类别", "训练", "验证", "判据摘要"]
tbl = doc.add_table(rows=1, cols=len(cols))
tbl.style = "Table Grid"
for i, c in enumerate(cols):
    cell = tbl.rows[0].cells[i]
    cell.text = c
    for pr in cell.paragraphs:
        pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pr.paragraph_format.space_after = Pt(0); pr.paragraph_format.space_before = Pt(0)
        for rr in pr.runs:
            rr.font.name = "微软雅黑"; rr._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑"); rr.font.bold = True; rr.font.size = Pt(7.5)

header_row = tbl.rows[0]._tr
trpr = header_row.get_or_add_trPr()
from docx.oxml import OxmlElement
tbl_header = OxmlElement("w:tblHeader")
tbl_header.set(qn("w:val"), "true")
trpr.append(tbl_header)

for row in rows:
    cells = tbl.add_row().cells
    for i, v in enumerate(row):
        cells[i].text = str(v)
        for pr in cells[i].paragraphs:
            pr.alignment = WD_ALIGN_PARAGRAPH.CENTER if i != 7 else WD_ALIGN_PARAGRAPH.LEFT
            pr.paragraph_format.space_after = Pt(0); pr.paragraph_format.space_before = Pt(0)
            for rr in pr.runs:
                rr.font.name = "微软雅黑"; rr._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑"); rr.font.size = Pt(7)

tot = tbl.add_row().cells
for i, v in enumerate(["合计", "", "", "", "", total_tr, total_va, ""]):
    tot[i].text = str(v)
    for pr in tot[i].paragraphs:
        pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pr.paragraph_format.space_after = Pt(0); pr.paragraph_format.space_before = Pt(0)
        for rr in pr.runs:
            rr.font.name = "微软雅黑"; rr._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑"); rr.font.size = Pt(7)

p = doc.add_paragraph()
r = p.add_run("注：训练/验证按图像随机划分；部分元素验证日期与训练重叠，泛化结论以日期独立 hold 为准。")
r.font.name = "微软雅黑"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑"); r.font.size = Pt(7.5)
p.paragraph_format.space_before = Pt(2)

out = r"C:\vlmdisaster\v2交付\文档\附件_数据集说明.docx"
doc.save(out)
print("saved", csv_path, out)
print("unmapped", [e for e in els if e not in src])
