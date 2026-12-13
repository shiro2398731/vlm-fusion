# -*- coding: utf-8 -*-
"""把第 3 页卡片下方注释合并进卡片（v2，显式按位置配对）。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

SRC = r"C:\vlmdisaster\v2交付\文档\课题描述_汇报.pptx"
OUT = r"C:\vlm-fusion\docs\课题描述_汇报.pptx"
NAVY = RGBColor(0x14, 0x21, 0x3D)
GRAY = RGBColor(0x4A, 0x4A, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation(SRC)
s = prs.slides[2]
cards = []
for sh in s.shapes:
    top = sh.top / 914400
    w = sh.width / 914400
    if sh.shape_type == 1 and 1.7 < top < 1.9 and 1.5 < w < 1.8:
        cards.append(sh)
print("cards", len(cards))

for card in cards:
    cx = card.left
    boxes = []
    for sh in list(s.shapes):
        if sh is card or sh.shape_type != 17 or not sh.has_text_frame:
            continue
        if abs(sh.left - cx) < 0.3 * 914400 and 1.8 < sh.top / 914400 < 3.7 and sh.text.strip():
            boxes.append(sh)
    boxes.sort(key=lambda x: x.top)
    texts = [b.text for b in boxes]
    print("card", card.left / 914400, "->", texts)
    for b in boxes:
        b._element.getparent().remove(b._element)
    tf = card.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if not texts:
        continue
    title = texts[0]
    rest = texts[1:]
    first = tf.paragraphs[0]
    r = first.add_run()
    r.text = title
    r.font.name = "微软雅黑"
    r.font.size = Pt(12)
    r.font.bold = True
    dark = title in ("融合层", "基座")
    r.font.color.rgb = WHITE if dark else NAVY
    first.alignment = 1
    for t in rest:
        for line in t.split("\n"):
            if not line.strip():
                continue
            p = tf.add_paragraph()
            p.alignment = 1
            rr = p.add_run()
            rr.text = line
            rr.font.name = "微软雅黑"
            rr.font.size = Pt(7.5)
            rr.font.color.rgb = RGBColor(0xD8, 0xE2, 0xEA) if dark else GRAY

prs.save(OUT)
print("saved", OUT)
