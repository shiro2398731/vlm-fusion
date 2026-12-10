# -*- coding: utf-8 -*-
"""生成 v2 研究方案汇报 PPT。"""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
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


def add_slide():
    return prs.slides.add_slide(BLANK)


def box(slide, x, y, w, h, text="", size=18, color=GRAY, bold=False, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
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


def header(slide, title, kicker=""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()
    box(slide, 0.6, 0.3, 12.1, 0.7, title, 28, NAVY, True)
    if kicker:
        box(slide, 0.6, 0.98, 12.1, 0.35, kicker, 13, TEAL, True)


def footer(slide, n):
    box(slide, 0.6, 7.05, 8.0, 0.3, "遥感灾害元素识别 v2 · 研究方案", 10, RGBColor(0x9A, 0x9A, 0x9A))
    box(slide, 11.9, 7.05, 0.8, 0.3, str(n), 10, RGBColor(0x9A, 0x9A, 0x9A), align=PP_ALIGN.RIGHT)


def bullets(slide, x, y, w, items, size=17, gap=0.52, color=GRAY):
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, lvl = item
        else:
            text, lvl = item, 0
        tb = slide.shapes.add_textbox(Inches(x + 0.3 * lvl), Inches(y + i * gap), Inches(w - 0.3 * lvl), Inches(0.5))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = ("• " if lvl == 0 else "– ") + text
        r.font.size = Pt(size - (2 if lvl else 0))
        r.font.name = FONT
        r.font.color.rgb = color


def table(slide, x, y, w, h, rows, col_w=None, header_fill=NAVY, size=14):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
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
                p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(size)
                    r.font.name = FONT
                    r.font.color.rgb = WHITE if ri == 0 else NAVY
                    r.font.bold = (ri == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if ri == 0 else (LIGHT if ri % 2 else WHITE)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
    return tbl


def metric(slide, x, y, w, h, number, label, color=TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
    card.adjustments[0] = 0.08
    box(slide, x + 0.15, y + 0.12, w - 0.3, 0.6, number, 28, color, True)
    box(slide, x + 0.15, y + 0.78, w - 0.3, 0.5, label, 12, GRAY)


# 1 封面
s = add_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
box(s, 0.9, 1.6, 11.5, 0.5, "遥感灾害元素识别 v2", 18, AMBER, True)
box(s, 0.9, 2.15, 11.5, 1.2, "从多源指数图到统一识别框架", 40, WHITE, True)
box(s, 0.9, 3.45, 11.5, 0.6, "自适应加权 · 物理强度 · 边界与下一步", 20, RGBColor(0xD8, 0xE2, 0xEA))
box(s, 0.9, 5.9, 8.0, 0.4, "研究方案汇报", 14, RGBColor(0xB8, 0xC4, 0xCE))
box(s, 10.2, 5.9, 2.4, 0.4, "2026.12", 14, RGBColor(0xB8, 0xC4, 0xCE), align=PP_ALIGN.RIGHT)

# 2 一句话结论
s = add_slide()
header(s, "一句话结论", "先给结论，再展开")
box(s, 0.6, 1.45, 12.0, 1.0, "38 个灾害元素已统一到一个可配置框架里；", 24, NAVY, True)
box(s, 0.6, 2.05, 12.0, 1.0, "自适应加权与物理强度已上线，边界也划清了。", 24, NAVY, True)
metric(s, 0.7, 3.35, 2.7, 1.35, "206/230", "部署口径准确率")
metric(s, 3.6, 3.35, 2.7, 1.35, "408/445", "4 张/类扩测")
metric(s, 6.5, 3.35, 2.7, 1.35, "603/651", "6 张/类扩测")
metric(s, 9.4, 3.35, 2.7, 1.35, "+55", "检索附录（357 样本）", AMBER)
box(s, 0.7, 5.2, 11.9, 1.3,
    "边界：水华 heavy 与绿潮 clean_water 受数据限制封存；向量直接进基座未成立；"
    "检索式附录作为可选方案保留。下一步用 UNet 编码器替换/补充三路特征。", 15, GRAY)
footer(s, 2)

# 3 问题与规模
s = add_slide()
header(s, "问题：38 个元素，一套框架", "元素多、数据源杂、标签口径不同")
stats = [("22", "深度融合", "三路特征 + 门控"), ("13", "特征堆叠", "逻辑回归 / 门控"), ("3", "规则", "InSAR ×2 + 耀斑")]
for i, (num, name, desc) in enumerate(stats):
    x = 0.7 + i * 4.1
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.45), Inches(3.7), Inches(1.75))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT; card.line.fill.background()
    box(s, x + 0.2, 1.55, 3.3, 0.7, num, 34, TEAL, True)
    box(s, x + 0.2, 2.18, 3.3, 0.35, name, 16, NAVY, True)
    box(s, x + 0.2, 2.55, 3.3, 0.4, desc, 12, GRAY)
bullets(s, 0.7, 3.5, 12.0, [
    "输入：元素对应的物理指数渲染图（光学 / 热红外 / 雷达 / 微波 / 测高 / 空间天气）",
    "输出：是否成灾、灾种、强度等级、判据；规则元素额外给物理量",
    "标签：以物理指数阈值为准（如叶绿素 P90：none / light / moderate / heavy）",
    "难点：每个元素样本量、分辨率、判据都不同，不能一个模型硬套",
], 17, 0.62)
footer(s, 3)

# 4 总体框架
s = add_slide()
header(s, "总体框架", "原始指数图 → 三路特征 + 物理特征 → 门控融合 → VLM 协同")
stages = [("原始指数图", "单通道/多通道渲染"), ("三路特征", "CLIP · ResNet · DINOv2"),
          ("物理特征", "均值/分位/极值"), ("门控融合", "逐样本权重"), ("VLM 判读", "Qwen3-VL-4B")]
x = 0.55
for i, (name, desc) in enumerate(stages):
    w = 2.0
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.0), Inches(w), Inches(1.5))
    card.fill.solid(); card.fill.fore_color.rgb = NAVY if i in (3, 4) else LIGHT
    card.line.fill.background()
    box(s, x + 0.12, 2.18, w - 0.24, 0.45, name, 17, WHITE if i in (3, 4) else NAVY, True)
    box(s, x + 0.12, 2.72, w - 0.24, 0.6, desc, 11, WHITE if i in (3, 4) else GRAY)
    if i < len(stages) - 1:
        box(s, x + w + 0.02, 2.55, 0.35, 0.4, "›", 26, TEAL, True, PP_ALIGN.CENTER)
    x += w + 0.30
box(s, 0.7, 4.0, 12.0, 0.45, "融合层：每路特征先投影到 256 维，门控按样本分配权重，再拼接进分类头", 15, GRAY)
bullets(s, 0.7, 4.65, 12.0, [
    "损失：交叉熵 − λ·权重熵 + λ·权重方差惩罚，避免门控塌到单路",
    "物理强度：6 个元素在融合特征上接 Ridge 回归，API 输出 intensity_physical",
    "VLM：deep 元素把分数与融合信息写成文本，与图像一起进 Qwen 判读",
], 15, 0.55)
footer(s, 4)

# 5 自适应加权
s = add_slide()
header(s, "自适应加权：逐样本分配权重", "旧版门控权重算了但分类头没用；v2 真正接进去")
bullets(s, 0.7, 1.45, 6.3, [
    "每路特征：Linear → LN → GELU → Dropout，投影到 256 维",
    "门控 MLP：三路原始特征 + 物理特征 → 三路权重",
    "加权拼接后进分类头；权重受过熵与均衡约束",
    "22 个 deep 元素全部接入；13 个 stack 中 5 个接门控",
], 16, 0.62)
bullets(s, 7.3, 1.45, 5.5, [
    ("权重检查：17 正常", 0),
    ("3 个退化元素经平衡重训修复", 1),
    ("2 个单路例外（验证集 100%）", 1),
    ("物理强度回归 12 元素 R² 0.59–0.996", 0),
], 16, 0.62)
box(s, 7.3, 4.25, 5.2, 1.3,
    "关键：门控不是装饰。逐样本加权后，火山 SO₂、沙尘等元素的验证集提升最明显。", 14, TEAL, True)
footer(s, 5)

# 6 效果
s = add_slide()
header(s, "效果：230 口径 195 → 206", "每次改动都先在 230 上复核，再扩测")
chart_data = CategoryChartData()
chart_data.categories = ["旧版", "纯门控", "混合", "调优", "平衡", "stack 补齐"]
chart_data.add_series("正确数", [195, 197, 200, 203, 205, 206])
chart_frame = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.7), Inches(1.4), Inches(7.2), Inches(4.6), chart_data)
chart = chart_frame.chart
chart.has_legend = False
chart.has_title = False
plot = chart.plots[0]
plot.has_data_labels = True
plot.data_labels.font.size = Pt(12)
plot.data_labels.font.name = FONT
plot.data_labels.number_format = '0'
plot.gap_width = 55
chart.value_axis.maximum_scale = 230
chart.value_axis.minimum_scale = 180
chart.value_axis.has_major_gridlines = False
chart.category_axis.tick_labels.font.size = Pt(11)
chart.category_axis.tick_labels.font.name = FONT
metric(s, 8.3, 1.5, 4.2, 1.1, "206/230", "部署口径（90%）")
metric(s, 8.3, 2.8, 4.2, 1.1, "93.8% → 94.6%", "验证集均值", AMBER)
box(s, 8.3, 4.1, 4.3, 1.6,
    "验证集 36 个可比元素：18 升、6 降、12 平。\n新增 stack 门控只上线验证集更好的元素。", 13, GRAY)
footer(s, 6)

# 7 扩测与日期
s = add_slide()
header(s, "扩测：445 / 660，以及日期独立验证", "数字对齐到 206 版配置")
rows = [["口径", "结果", "说明"],
        ["230 部署", "206/230", "2 张/类"],
        ["445 扩测", "408/445", "4 张/类，差量补 3 元素"],
        ["660 扩测", "603/651（92.7%）", "6 张/类，同口径"],
        ["检索附录", "287/357（80.4%）", "232→287，+55"]]
table(s, 0.7, 1.45, 6.6, 2.6, rows, [1.2, 1.6, 2.4], size=12)
box(s, 0.7, 4.3, 6.6, 2.2,
    "日期独立复评（同分布 → 日期独立）：\n"
    "volcano_so2  100% → 90.8%\n"
    "snow_swe  98.0%　coastal_sla 98.0%\n"
    "snowstorm 97.4%", 14, GRAY)
box(s, 7.6, 1.45, 5.0, 4.8,
    "为什么要单列日期：\n"
    "训练/验证按图像随机划分，99% 的验证日期也出现在训练里；同一天相似图会让分数偏乐观。\n\n"
    "处理：日期不进模型；用日期独立集复评，把虚高标出来。", 15, NAVY)
footer(s, 7)

# 8 向量
s = add_slide()
header(s, "向量：直接进基座不通，换检索式附录", "同一件事的两种用法")
box(s, 0.7, 1.45, 5.8, 2.4,
    "直接注入（六轮）\n"
    "前缀 token / 软提示 / 扩训 / 跨层 / 冻结前缀\n"
    "→ 均无稳定增益，门控学成 0\n"
    "结论：当前数据量下不成立，写边界。", 14, GRAY)
box(s, 7.0, 1.45, 5.7, 2.4,
    "检索式附录（换路）\n"
    "向量只做索引，检索相似训练样本，标签作为参考文本\n"
    "→ 357 样本：232/357 → 287/357（+55）\n"
    "→ 可选配置，默认关；判级不变。", 14, TEAL, True)
rows = [["元素", "基线", "加附录", "样本"],
        ["gpm_nt", "144", "185", "241"],
        ["wave", "15", "19", "28"],
        ["coral_dhw", "73", "83", "88"],
        ["合计", "232（65.0%）", "287（80.4%）", "357"]]
table(s, 0.7, 4.25, 7.6, 2.1, rows, [1.6, 1.6, 1.6, 1.0], size=12)
box(s, 8.6, 4.25, 4.1, 2.1,
    "结论：\n方向稳定为正；\n尚未设为默认，\n避免把“提示词收益”\n误当成判级提升。", 13, GRAY)
footer(s, 8)

# 9 边界
s = add_slide()
header(s, "边界：哪些没做成，为什么", "负结果也是结果")
cards = [
    ("水华 heavy", "9km 6 窗口；4km 0；OLCI 300m 8 天仅 1 个（P90 21.0）。数据太稀，封存。", AMBER),
    ("绿潮 clean_water", "补样本 87.8%→81.6%/79.6%；独立日期重训 76.3%，clean 0/16。样本与特征不够。", AMBER),
    ("向量进基座", "六轮注入 + 强度回归均无稳定增益；当前数据量下不成立。", RGBColor(0xC0, 0x5A, 0x5A)),
    ("12 个元素无日期 hold", "可用日期不足，无法切干净；答辩需说明泛化口径。", RGBColor(0xC0, 0x5A, 0x5A)),
]
for i, (title, body, color) in enumerate(cards):
    x = 0.7 + (i % 2) * 6.2
    y = 1.45 + (i // 2) * 2.55
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(5.8), Inches(2.2))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT; card.line.fill.background()
    box(s, x + 0.2, y + 0.12, 5.4, 0.4, title, 17, color, True)
    box(s, x + 0.2, y + 0.6, 5.4, 1.4, body, 12, GRAY)
footer(s, 9)

# 10 下一步
s = add_slide()
header(s, "下一步：把编码器换掉，把数据补对", "研究方案")
items = [
    ("UNet 编码器试点", "原始指数图 → UNet → 多尺度特征，替换/补充三路特征；先选 3–4 个元素"),
    ("强度辅助头", "把物理强度回归扩展到更多元素，作为辅助输出与复核信号"),
    ("定向补数据", "按 HAEDAT 事件日期下载 OLCI，而不是盲扫；绿潮找独立日期 clean 场景"),
    ("评测扩覆盖", "6 张/类常态化；给 12 个无 hold 元素补日期独立集"),
]
for i, (name, desc) in enumerate(items):
    y = 1.5 + i * 1.3
    num = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.75), Inches(y + 0.05), Inches(0.5), Inches(0.5))
    num.fill.solid(); num.fill.fore_color.rgb = TEAL; num.line.fill.background()
    box(s, 0.75, y + 0.1, 0.5, 0.4, str(i + 1), 14, WHITE, True, PP_ALIGN.CENTER)
    box(s, 1.5, y, 4.5, 0.4, name, 17, NAVY, True)
    box(s, 1.5, y + 0.42, 11.2, 0.5, desc, 13, GRAY)
footer(s, 10)

# 11 时间安排
s = add_slide()
header(s, "时间安排", "6 周，先试点再铺开")
rows = [["周", "任务", "产出"],
        ["第 1–2 周", "UNet 编码器试点 + 强度辅助头", "3–4 元素小规模对比"],
        ["第 3–4 周", "定向补数据、重训", "事件集 / 独立日期样本"],
        ["第 5–6 周", "全量评测、论文图表", "445/660 扩测与新框架"],
        ["第 7 周", "答辩材料", "PPT / 报告 / 演示"]]
table(s, 0.7, 1.5, 12.0, 3.2, rows, [1.2, 4.0, 3.5], size=14)
box(s, 0.7, 5.1, 12.0, 0.8, "原则：先小规模验证，再上全量；负结果进文档，不删。", 16, TEAL, True)
footer(s, 11)

# 12 小结
s = add_slide()
header(s, "小结", "能讲清楚的三件事")
bullets(s, 0.7, 1.5, 12.0, [
    "已完成：38 元素统一框架、自适应门控、物理强度，206/230（408/445、603/651）",
    "有边界：水华 heavy、绿潮 clean 受数据限制；向量直接进基座不成立；检索附录可选正向",
    "下一步：UNet 编码器试点、定向补数据、评测扩覆盖",
], 19, 0.85)
box(s, 0.7, 4.6, 12.0, 1.3,
    "答辩口径：只讲做成的与做不成的，不把“可选实验”说成“已上线”，不把同分布验证说成泛化准确率。",
    16, NAVY, True)
footer(s, 12)

out = r"C:\vlm-fusion\docs\研究方案_汇报.pptx"
prs.save(out)
print("saved", out, "slides", len(prs.slides))
