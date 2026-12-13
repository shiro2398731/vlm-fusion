# -*- coding: utf-8 -*-
"""重排第 3 页流程图卡片：文字留在框内，居中、分层、等宽；保留现有文字。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

SRC = r"C:\vlmdisaster\v2交付\文档\课题描述_汇报.pptx"
OUT = r"C:\vlm-fusion\docs\课题描述_汇报.pptx"
NAVY = RGBColor(0x14, 0x21, 0x3D)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
GRAY = RGBColor(0x4A, 0x4A, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_TEXT = RGBColor(0xE6, 0xEE, 0xF5)
FONT = "微软雅黑"

prs = Presentation(SRC)
s = prs.slides[2]

cards = []
for sh in s.shapes:
    top = sh.top / 914400
    w = sh.width / 914400
    if sh.shape_type == 1 and 1.6 < top < 1.95 and 1.4 < w < 1.85:
        cards.append(sh)

# 读出每张卡的文字（按标题识别），并删旧箭头
texts = {}
for card in cards:
    paras = [p.text.strip() for p in card.text_frame.paragraphs if p.text.strip()]
    if paras:
        texts[paras[0]] = paras
for sh in list(s.shapes):
    if sh.has_text_frame and sh.text.strip() == "›":
        sh._element.getparent().remove(sh._element)

order = ["原始数据/渲染", "并发特征", "融合层", "基座", "逆地理编码", "LLM 评估"]
cards_sorted = sorted(cards, key=lambda c: c.left)
# 用标题匹配
mapped = []
for name in order:
    match = None
    for c in cards_sorted:
        ps = [p.text.strip() for p in c.text_frame.paragraphs if p.text.strip()]
        if ps and ps[0] == name:
            match = c
            break
    mapped.append(match)
print("mapped", [m is not None for m in mapped])

n = len(order)
margin = 0.3
gap = 0.22
w_in = (13.333 - 2 * margin - (n - 1) * gap) / n
h_in = 1.75
y_in = 1.72
for i, name in enumerate(order):
    card = mapped[i]
    if card is None:
        continue
    x = margin + i * (w_in + gap)
    card.left = Inches(x)
    card.top = Inches(y_in)
    card.width = Inches(w_in)
    card.height = Inches(h_in)
    dark = name in ("融合层", "基座")
    lines = texts.get(name, [name])
    tf = card.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.07)
    tf.margin_right = Inches(0.07)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    # 标题
    p = tf.paragraphs[0]
    p.alignment = 1
    r = p.add_run()
    r.text = lines[0]
    r.font.name = FONT
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = WHITE if dark else NAVY
    # 第二行（小注/副标题）
    idx = 1
    if len(lines) > 1 and len(lines[1]) < 18:
        p = tf.add_paragraph()
        p.alignment = 1
        p.space_before = Pt(3)
        r = p.add_run()
        r.text = lines[1]
        r.font.name = FONT
        r.font.size = Pt(8.5)
        r.font.color.rgb = LIGHT_TEXT if dark else TEAL
        idx = 2
    # 剩余为说明
    for line in lines[idx:]:
        for part in line.split("\n"):
            if not part.strip():
                continue
            p = tf.add_paragraph()
            p.alignment = 1
            p.space_before = Pt(2)
            r = p.add_run()
            r.text = part.strip()
            r.font.name = FONT
            r.font.size = Pt(8)
            r.font.color.rgb = LIGHT_TEXT if dark else GRAY
    # 箭头
    if i < n - 1:
        ax = x + w_in + 0.02
        tb = s.shapes.add_textbox(Inches(ax), Inches(y_in + 0.72), Inches(0.18), Inches(0.3))
        p = tb.text_frame.paragraphs[0]
        p.alignment = 1
        r = p.add_run()
        r.text = "→"
        r.font.name = FONT
        r.font.size = Pt(12)
        r.font.bold = True
        r.font.color.rgb = TEAL

prs.save(OUT)
print("saved", OUT)
