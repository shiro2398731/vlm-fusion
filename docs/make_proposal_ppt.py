# -*- coding: utf-8 -*-
"""课题描述 PPT（5 页）：题目 / 背景 / 大纲+增量 / 进度 / 风险。"""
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


def bullets(s, x, y, w, items, size=16, gap=0.55):
    for i, item in enumerate(items):
        tb = s.shapes.add_textbox(Inches(x), Inches(y + i * gap), Inches(w), Inches(0.5))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run(); r.text = "• " + item
        r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = GRAY


def table(s, x, y, w, h, rows, col_w=None, size=12, align_center=True):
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
                p.alignment = (PP_ALIGN.CENTER if ci else PP_ALIGN.LEFT) if align_center else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(size); r.font.name = FONT
                    r.font.color.rgb = WHITE if ri == 0 else NAVY
                    r.font.bold = (ri == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if ri == 0 else (LIGHT if ri % 2 else WHITE)
            cell.margin_top = Inches(0.03); cell.margin_bottom = Inches(0.03)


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

# 3 技术路线大纲 + 版本增量
s = slide()
header(s, "技术路线与版本增量", "四个模块，三代迭代")
box(s, 0.7, 1.38, 12.0, 0.4,
    "目标：可配置框架，覆盖 38 元素，输出灾种、强度与判据，支持统一评测与部署。", 13, NAVY, True)
# 左侧大纲
box(s, 0.7, 1.95, 5.6, 0.35, "实现大纲", 14, TEAL, True)
mods = [
    ("01", "元素与数据", "38 元素分类；指数渲染；标签口径"),
    ("02", "特征与融合", "CLIP/ResNet/DINOv2 + 物理；门控"),
    ("03", "强度与 VLM", "物理强度回归；Qwen 协同判读"),
    ("04", "评测与部署", "230/445/660；日期独立；API"),
]
for i, (num, name, desc) in enumerate(mods):
    y = 2.35 + i * 0.95
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(y), Inches(5.55), Inches(0.82))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT; card.line.fill.background()
    box(s, 0.85, y + 0.12, 0.5, 0.35, num, 15, TEAL, True)
    box(s, 1.35, y + 0.08, 1.8, 0.35, name, 14, NAVY, True)
    box(s, 3.15, y + 0.1, 3.0, 0.6, desc, 10, GRAY)
# 右侧版本增量
box(s, 6.55, 1.95, 6.0, 0.35, "版本增量", 14, TEAL, True)
rows = [["版本", "关键改动", "结果"],
        ["V1", "单元素单模型\n固定流程", "195/230"],
        ["V2", "逐样本门控\n+ stack 门控", "206/230\n408/445 · 603/651"],
        ["V3", "补样本 / 向量注入\n检索式附录", "补样本封存\n向量未成立；附录 +55"]]
table(s, 6.55, 2.35, 6.05, 2.95, rows, [0.8, 2.4, 2.3], size=10)
box(s, 6.55, 5.55, 6.05, 1.0,
    "V3 说明：补样本与向量直接注入是负结果；检索式附录（232→287）可选、默认关。", 11, GRAY)
footer(s, 3)

# 4 进度安排（详细）
s = slide()
header(s, "进度安排", "8 周，逐周有交付物")
rows = [["周", "任务", "交付物 / 验收"],
        ["W1", "元素体系梳理、标签口径确认", "38 元素清单与阈值表"],
        ["W2", "数据渲染与训练集整理", "各元素样本与划分"],
        ["W3", "三路特征提取与融合层搭建", "特征缓存、门控网"],
        ["W4", "自适应门控训练与调优", "230 口径验证 ≥200"],
        ["W5", "物理强度回归与 API 接入", "强度输出与一致性检查"],
        ["W6", "扩测与日期独立验证", "445/660 报告、边界文档"],
        ["W7", "论文图表与阶段报告", "图表、报告初稿"],
        ["W8", "答辩材料与演示", "PPT、演示、交付包"]]
table(s, 0.7, 1.4, 12.0, 4.6, rows, [0.7, 4.3, 5.0], size=12)
box(s, 0.7, 6.2, 12.0, 0.6,
    "里程碑：W4 门控达标；W6 扩测完成；W8 答辩材料齐。负结果同步进文档。", 13, TEAL, True)
footer(s, 4)

# 5 风险与保障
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
footer(s, 5)

out = r"C:\vlm-fusion\docs\课题描述_汇报.pptx"
prs.save(out)
print("saved", out, len(prs.slides))
