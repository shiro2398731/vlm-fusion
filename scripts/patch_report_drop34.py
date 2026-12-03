# -*- coding: utf-8 -*-
"""删除 3.4 外部日期验证：标题、两段正文、外部对照表，以及结论里的对应句。"""
import shutil

from docx import Document

SRC = r"C:\vlmdisaster\v2交付\文档\阶段性报告.docx"
TMP = SRC + ".tmp.docx"

d = Document(SRC)

# 1) 删除 3.4 的标题与两段正文（按文字匹配，避免误删）
to_drop = []
for p in d.paragraphs:
    t = p.text.strip()
    if t.startswith("3.4 外部日期验证") or t.startswith("从数据里挑出日期不与训练集重叠") \
            or t.startswith("七个元素合计 4 个提升"):
        to_drop.append(p)
for p in to_drop:
    p._element.getparent().remove(p._element)

# 2) 删除外部对照表（表头：元素 | 原 v1 模型 | 本阶段配置）
for tb in list(d.tables):
    head = " ".join(c.text.strip() for c in tb.rows[0].cells)
    if "原 v1 模型" in head and "本阶段配置" in head:
        tb._element.getparent().remove(tb._element)

# 3) 结论里删掉“外部日期验证没有回退”
for p in d.paragraphs:
    if "外部日期验证没有回退" in p.text:
        txt = p.text.replace("；外部日期验证没有回退。", "。").replace("，外部日期验证没有回退。", "。")
        if p.runs:
            p.runs[0].text = txt
            for r in p.runs[1:]:
                r.text = ""
        break

d.save(TMP)
try:
    shutil.move(TMP, SRC)
    print("REPLACED")
except Exception as e:
    dst = SRC.replace(".docx", "_删34.docx")
    shutil.move(TMP, dst)
    print("LOCKED ->", dst)

# 复核
d2 = Document(SRC)
left = [p.text.strip() for p in d2.paragraphs if "外部" in p.text or "3.4" in p.text]
print("remaining refs:", left[:6])
print("tables:", len(d2.tables))
