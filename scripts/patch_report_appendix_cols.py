# -*- coding: utf-8 -*-
"""给阶段性报告附录的元素表加两列：v2 融合方式、测试准确率。"""
import json
import shutil

import yaml
from docx import Document

SRC = r"C:\vlmdisaster\v2交付\文档\阶段性报告.docx"
TMP = SRC + ".tmp.docx"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
EV = r"C:\vlm-fusion\docs\config_eval.json"

cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
ev = json.load(open(EV, encoding="utf-8"))["elements"]

d = Document(SRC)
tb = d.tables[4]
tb.add_column(__import__("docx").shared.Inches(1.6))
tb.add_column(__import__("docx").shared.Inches(1.6))

hdr = tb.rows[0].cells
hdr[-2].text = "v2 融合方式"
hdr[-1].text = "测试准确率（样本数）"

for row in tb.rows[1:]:
    el = row.cells[1].text.strip()
    c = cfg.get(el) or {}
    mode = ((c.get("fusion") or {}).get("mode") or [""])[0]
    if mode == "decision":
        mode = "数值规则"
    r = ev.get(el) or {}
    acc = "%d/%d" % (r.get("ok", 0), r.get("n", 0)) if r.get("n") else "—"
    row.cells[-2].text = mode or "—"
    row.cells[-1].text = acc

d.save(TMP)
try:
    shutil.move(TMP, SRC)
    print("REPLACED")
except Exception as e:
    dst = SRC.replace(".docx", "_加列.docx")
    shutil.move(TMP, dst)
    print("LOCKED ->", dst)

# 复核表头与两行
d2 = Document(SRC)
tb2 = d2.tables[4]
print("cols", len(tb2.rows[0].cells), "rows", len(tb2.rows))
for row in [tb2.rows[0], tb2.rows[1], tb2.rows[10]]:
    print(" | ".join(c.text.strip()[:22] for c in row.cells))
