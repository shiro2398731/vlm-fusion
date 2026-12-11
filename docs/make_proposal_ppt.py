# -*- coding: utf-8 -*-
"""课题描述 PPT（6 页）。"""
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

NAVY = RGBColor(0x14, 0x21, 0x3D)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
AMBER = RGBColor(0xE9, 0xC4, 0x6A)
GRAY = RGBColor(0x4A, 0x4A, 0x4A)
LIGHT = RGBColor(0xF4, 0xF6, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def box(s, x, y, w, h, text, size=18, color=GRAY, bold=False, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.name = FONT
    return tb


def header(s, title, kicker=""):
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    box(s, 0.6, 0.3, 12.1, 0.7, title, 28, NAVY, True)
    if kicker:
        box(s, 0.6, 0.98, 12.1, 0.35, kicker, 13, TEAL, True)


def footer(s, n):
    box(s, 0.6, 7.05, 9.0, 0.3, "课题描述 · 多源遥感灾害元素识别", 10, RGBColor(0x9A, 0x9A, 0x9A))
    box(s, 11.9, 7.05, 0.8, 0.3, str(n), 10, RGBColor(0x9A, 0x9A, 0x9A), align=PP_ALIGN.RIGHT)


def bullets(s, x, y, w, items, size=17, gap=0.58):
    for i, item in enumerate(items):
        tb = s.shapes.add_textbox(Inches(x), Inches(y + i * gap), Inches(w), Inches(0.5))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run(); r.text = "• " + item
        r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = GRAY


def table(s, x, y, w, h, rows, col_w=None, size=13):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(w * cw / total)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if ci else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(size); r.font.name = FONT
                    r.font.color.rgb = WHITE if ri == 0 else NAVY
                    r.font.bold = (ri == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if ri == 0 else (LIGHT if ri % 2 else WHITE)
            cell.margin_top = Inches(0.04); cell.margin_bottom = Inches(0.04)


# 1 封面
s = slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
box(s, 0.9, 1.7, 11.6, 0.5, "课题描述", 18, AMBER, True)
box(s, 0.9, 2.25, 11.6, 1.6, "多源遥感灾害元素\n智能识别与融合方法研究", 36, WHITE, True)
box(s, 0.9, 4.35, 11.6, 0.5, "统一元素体系 · 自适应加权 · 物理强度约束", 18, RGBColor(0xD8, 0xE2, 0xEA))
box(s, 0.9, 6.0, 8.0, 0.4, "汇报人：________", 13, RGBColor(0xB8, 0xC4, 0xCE))
box(s, 10.2, 6.0, 2.4, 0.4, "2026.12", 13, RGBColor(0xB8, 0xC4, 0xCE), align=PP_ALIGN.RIGHT)

# 2 背景
s = slide()
header(s, "研究背景与意义", "灾害元素多、数据源杂，单一模型覆盖不了")
bullets(s, 0.7, 1.5, 12.0, [
    "灾害类型多：洪涝、干旱、热浪、火山、沙尘、海冰、水华、绿潮等 38 类元素",
    "数据源杂：光学、热红外、SAR、微波、测高、空间天气，分辨率与物理量各不相同",
    "判据不统一：每类元素有自己的物理指数与阈值，标签口径必须可解释",
    "现有做法：单元素单模型，重复建设、泛化差、难以统一评测与部署",
], 17, 0.72)
box(s, 0.7, 4.75, 5.9, 1.5,
    "问题：能不能用一套框架，\n覆盖多元素、多数据源，\n并保持物理可解释？", 17, NAVY, True)
box(s, 6.9, 4.75, 5.8, 1.5,
    "意义：统一识别与评测，\n为灾害监测提供可部署、\n可复核的智能判读能力。", 17, TEAL, True)
footer(s, 2)

# 3 实现大纲
s = slide()
header(s, "实现大纲", "一个目标，四个模块")
box(s, 0.7, 1.4, 12.0, 0.5,
    "目标：构建可配置的遥感灾害元素识别框架，输出灾种、强度与判据，支持统一评测与部署。", 15, NAVY, True)
mods = [
    ("01", "元素与数据体系", "38 元素分类；物理指数渲染；标签阈值与口径统一"),
    ("02", "多路特征与融合", "CLIP / ResNet / DINOv2 + 物理特征；逐样本自适应门控"),
    ("03", "物理强度与 VLM", "强度回归；Qwen 协同判读；分数文本与图像联合"),
    ("04", "评测与部署", "230/445/660 扩测；日期独立验证；API 服务"),
]
for i, (num, name, desc) in enumerate(mods):
    x = 0.7 + (i % 2) * 6.15
    y = 2.1 + (i // 2) * 2.25
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(5.85), Inches(1.95))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT; card.line.fill.background()
    box(s, x + 0.25, y + 0.15, 0.8, 0.5, num, 22, TEAL, True)
    box(s, x + 1.05, y + 0.18, 4.5, 0.4, name, 17, NAVY, True)
    box(s, x + 0.25, y + 0.75, 5.3, 1.0, desc, 12, GRAY)
footer(s, 3)

# 4 技术路线
s = slide()
header(s, "技术路线", "从指数图到可解释判读")
stages = [("指数图", "单/多通道渲染"), ("特征提取", "三路视觉 + 物理"), ("自适应融合", "逐样本权重"),
          ("判读输出", "类别/强度/判据"), ("评测部署", "扩测 + API")]
x = 0.55
for i, (name, desc) in enumerate(stages):
    w = 2.0
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.8), Inches(w), Inches(1.35))
    card.fill.solid(); card.fill.fore_color.rgb = NAVY if i in (2, 3) else LIGHT
    card.line.fill.background()
    box(s, x + 0.1, 1.95, w - 0.2, 0.4, name, 16, WHITE if i in (2, 3) else NAVY, True)
    box(s, x + 0.1, 2.45, w - 0.2, 0.5, desc, 11, WHITE if i in (2, 3) else GRAY)
    if i < len(stages) - 1:
        box(s, x + w + 0.02, 2.3, 0.3, 0.4, "›", 24, TEAL, True, PP_ALIGN.CENTER)
    x += w + 0.32
bullets(s, 0.7, 3.65, 12.0, [
    "特征：三路视觉嵌入 + 物理统计量，统一投影后进融合层",
    "融合：门控按样本分配权重，熵与均衡约束防止退化",
    "判读：分类头与物理强度回归，Qwen 负责文本化判读与复核",
    "评测：同分布、日期独立、外部数据三种口径分开报告",
], 15, 0.6)
footer(s, 4)

# 5 进度与成果
s = slide()
header(s, "进度安排与预期成果", "先试点，再铺开")
rows = [["阶段", "任务", "产出"],
        ["第 1–2 周", "框架梳理与元素体系", "38 元素清单与标签口径"],
        ["第 3–4 周", "多路特征与自适应融合", "融合层与验证结果"],
        ["第 5–6 周", "物理强度、VLM 协同与评测", "扩测报告与边界文档"],
        ["第 7 周", "论文与答辩材料", "报告 / PPT / 演示"]]
table(s, 0.7, 1.45, 12.0, 2.7, rows, [1.1, 4.2, 3.6], size=13)
box(s, 0.7, 4.85, 5.9, 1.6, "预期成果：\n统一识别框架与配置\n评测报告与边界说明\n论文 / 答辩材料", 14, NAVY)
box(s, 6.9, 4.85, 5.8, 1.6, "创新点：\n逐样本自适应门控\n物理强度与判据约束\n多口径评测体系", 14, TEAL, True)
footer(s, 5)

# 6 风险与保障
s = slide()
header(s, "风险与保障", "把不确定的地方提前说清楚")
bullets(s, 0.7, 1.5, 12.0, [
    "数据风险：部分元素样本不足（水华 heavy、绿潮 clean）→ 定向补采 / 明确边界",
    "算力风险：多模型与 VLM 并存，显存紧张 → 分阶段加载、服务化部署",
    "评测风险：同分布与日期独立口径不同 → 分开报告，不混用数字",
    "进度风险：实验周期不可控 → 先小规模试点，再全量铺开",
], 17, 0.8)
box(s, 0.7, 5.0, 12.0, 1.1,
    "保障：每个阶段有可交付物；负结果进文档；不把“可选实验”写成“已上线”。", 16, NAVY, True)
footer(s, 6)

out = r"C:\vlm-fusion\docs\课题描述_汇报.pptx"
prs.save(out)
print("saved", out, len(prs.slides))
