# -*- coding: utf-8 -*-
"""把交付物里的“元素”统一换成“灾种”（保留排版与用户文字）。"""
import csv
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from docx import Document
from pptx import Presentation

# 1) PPT：只替换文字，不动版式
ppt = r"C:\vlmdisaster\v2交付\文档\1111.pptx"
prs = Presentation(ppt)
n = 0
for s in prs.slides:
    for sh in s.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if "元素" in r.text:
                    r.text = r.text.replace("每个元素", "每个灾种").replace("灾害元素", "灾害").replace("元素", "灾种")
                    n += 1
prs.save(ppt)
print("ppt runs", n)

# 2) DOCX 文本替换
def fix_docx(path):
    doc = Document(path)
    c = 0
    for p in doc.paragraphs:
        for r in p.runs:
            if "元素" in r.text:
                r.text = r.text.replace("元素", "灾种")
                c += 1
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        if "元素" in r.text:
                            r.text = r.text.replace("元素", "灾种")
                            c += 1
    doc.save(path)
    print(path.split("\\")[-1], "runs", c)

for p in [
    r"C:\vlmdisaster\v2交付\文档\课题描述_讲稿备忘.docx",
    r"C:\vlmdisaster\v2交付\文档\附件_各元素准确度.docx",
    r"C:\vlmdisaster\v2交付\文档\附件_数据集说明.docx",
    r"C:\vlmdisaster\v2交付\文档\汇报前检查清单.docx",
]:
    try:
        fix_docx(p)
    except Exception as e:
        print("skip", p, type(e).__name__, str(e)[:80])

# 3) CSV 表头
for p in [r"C:\vlmdisaster\v2交付\文档\附件_各元素准确度.csv",
          r"C:\vlmdisaster\v2交付\文档\附件_数据集说明.csv"]:
    try:
        rows = list(csv.reader(open(p, encoding="utf-8-sig")))
        for r in rows:
            for i, v in enumerate(r):
                r[i] = v.replace("元素", "灾种")
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(rows)
        print("csv", p.split("\\")[-1])
    except Exception as e:
        print("csv skip", p, type(e).__name__)
