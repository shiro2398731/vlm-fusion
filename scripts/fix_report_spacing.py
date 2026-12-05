# -*- coding: utf-8 -*-
"""统一报告的段落间距与行距。"""
import shutil

from docx import Document
from docx.shared import Pt

SRC = r"C:\vlmdisaster\v2交付\文档\阶段性报告.docx"
TMP = SRC + ".tmp.docx"

d = Document(SRC)

# 文档默认样式
st = d.styles["Normal"]
st.paragraph_format.space_before = Pt(0)
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.line_spacing = 1.25


def is_heading(p):
    t = p.text.strip()
    if p.style and p.style.name.lower().startswith("heading"):
        return True
    if t.startswith(("一、", "二、", "三、", "四、", "五、", "附")):
        return True
    if len(t) > 2 and t[0].isdigit() and t[1] == "." and t[2].isdigit():
        return True
    return False


def compact(p, heading=False):
    pf = p.paragraph_format
    pf.line_spacing = 1.15 if heading else 1.25
    pf.space_before = Pt(10 if heading else 0)
    pf.space_after = Pt(6 if heading else 4)


for p in d.paragraphs:
    compact(p, is_heading(p))

for tb in d.tables:
    for row in tb.rows:
        for c in row.cells:
            for p in c.paragraphs:
                pf = p.paragraph_format
                pf.line_spacing = 1.0
                pf.space_before = Pt(0)
                pf.space_after = Pt(0)

d.save(TMP)
try:
    shutil.move(TMP, SRC)
    print("REPLACED")
except Exception:
    dst = SRC.replace(".docx", "_排好.docx")
    shutil.move(TMP, dst)
    print("LOCKED ->", dst)

# 抽查
d2 = Document(SRC)
for i, p in enumerate(d2.paragraphs[:8]):
    pf = p.paragraph_format
    print(i, pf.line_spacing, pf.space_before, pf.space_after, p.text[:20])
