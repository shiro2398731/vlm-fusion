# -*- coding: utf-8 -*-
"""核对最终 PPT 文本与数字。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pptx import Presentation

p = r"C:\vlmdisaster\v2交付\文档\课题描述_汇报.pptx"
prs = Presentation(p)
all_text = []
for i, s in enumerate(prs.slides, 1):
    print("===", i)
    for sh in s.shapes:
        if sh.has_text_frame and sh.text.strip():
            t = sh.text.replace("\n", " | ")
            all_text.append(t)
            print(" -", t[:220])
        if sh.has_table:
            for r in sh.table.rows:
                cells = " / ".join(c.text.replace("\n", " ") for c in r.cells)
                all_text.append(cells)
                print("  T:", cells)

joined = "\n".join(all_text)
checks = ["206/230", "408/445", "603/651", "195/230", "+55", "195"]
print("\nCHECKS")
for c in checks:
    print(c, "OK" if c in joined else "MISSING")
print("slides", len(prs.slides))
