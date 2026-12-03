# -*- coding: utf-8 -*-
"""生成给老师的汇报幻灯片（16:9，10 页）。"""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

DARK = RGBColor(0x0F, 0x17, 0x2A)
ACCENT = RGBColor(0x2D, 0x6C, 0xDF)
GRAY = RGBColor(0x55, 0x5F, 0x6D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xEE, 0xF3, 0xFB)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def bg(slide, color=DARK):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def text(slide, x, y, w, h, s, size=20, color=WHITE, bold=False, align=PP_ALIGN.LEFT, font="微软雅黑"):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = s
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.name = font
    return box


def bullets(slide, x, y, w, h, items, size=18, color=WHITE, gap=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        r = p.add_run()
        r.text = it
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = "微软雅黑"
    return box


def table(slide, x, y, w, h, rows, col_w=None, size=13):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    tbl = shape.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size)
            r.font.name = "微软雅黑"
            r.font.bold = ri == 0
            r.font.color.rgb = DARK if ri else GRAY
            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT
    return shape


def title(slide, s, sub=""):
    text(slide, 0.7, 0.35, 11.9, 0.8, s, 30, WHITE, True)
    if sub:
        text(slide, 0.7, 1.1, 11.9, 0.5, sub, 15, RGBColor(0x9A, 0xB4, 0xD8))


# 1 封面
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
text(s, 0.9, 2.2, 11.5, 1.1, "遥感灾害元素判定 v2", 44, WHITE, True)
text(s, 0.9, 3.3, 11.5, 0.8, "三路深度网络 + 融合层 + 大模型协同判读", 24, RGBColor(0x9A, 0xB4, 0xD8))
text(s, 0.9, 5.6, 11.5, 0.6, "阶段性汇报 · 2026-12", 16, RGBColor(0x77, 0x8A, 0xA8))

# 2 结论
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "一页结论")
bullets(s, 0.8, 1.7, 11.8, 5.2, [
    "按老师第二轮要求，框架已全部搭完并全元素跑通",
    "部署质量：38/38 全融合；33 融合版本 112/204 → 169/204；全 38 元素 195/230",
    "大模型协同：分数级已通（守卫修正 wildfire/haze）",
    "特征级协同（融合向量进基座）：六轮尝试无增益，是明确边界",
    "弱项：bloom 的 heavy 类缺数据、green_tide 83.7% 受数据量限制",
], 22, WHITE, 14)

# 3 对照
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "老师要求 → 实现")
text(s, 0.8, 1.5, 11.8, 0.5, "“渲染图特征利用不全，组合深度网络补视觉特征，融合后交大模型协同分类”", 16,
     RGBColor(0x9A, 0xB4, 0xD8))
table(s, 0.8, 2.2, 11.7, 3.9, [
    ["要求", "实现", "状态"],
    ["渲染图 + 深度网络补视觉特征", "ResNet50 + DINOv2 双视觉分支", "完成"],
    ["语义特征", "CLIP ViT-B/32 嵌入", "完成"],
    ["三路并发 → 融合层", "DeepFusion（可训练）+ 堆叠 + 规则", "完成，36 元素"],
    ["大模型协同分类", "融合分数文本 → Qwen 联合 LoRA", "分数级完成"],
    ["模型/LLM 可配置", "逐元素 YAML + 本地/API", "完成"],
], [3.6, 6.2, 1.9])

# 4 架构
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "架构")
boxes = [
    (0.8, 2.2, "CLIP 语义", "512 维"),
    (0.8, 3.6, "ResNet50 视觉", "2048 维"),
    (0.8, 5.0, "DINOv2 视觉", "384 维"),
]
for x, y, a, b in boxes:
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(2.5), Inches(1.0))
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0x1D, 0x2A, 0x44); sh.line.color.rgb = ACCENT
    tf = sh.text_frame; tf.word_wrap = True
    tf.text = a + "\n" + b
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(15); r.font.color.rgb = WHITE; r.font.name = "微软雅黑"
mid = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.0), Inches(3.2), Inches(2.6), Inches(1.8))
mid.fill.solid(); mid.fill.fore_color.rgb = LIGHT; mid.line.color.rgb = ACCENT
mid.text_frame.text = "深度融合层\nDeepFusion\n(gate + MLP)"
for p in mid.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(14); r.font.color.rgb = DARK; r.font.name = "微软雅黑"; r.font.bold = True
llm = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.4), Inches(3.2), Inches(2.4), Inches(1.8))
llm.fill.solid(); llm.fill.fore_color.rgb = ACCENT; llm.line.color.rgb = ACCENT
llm.text_frame.text = "Qwen3-VL-4B\n协同判读\n(+ joint LoRA)"
for p in llm.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(14); r.font.color.rgb = WHITE; r.font.name = "微软雅黑"
out = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.4), Inches(3.2), Inches(2.2), Inches(1.8))
out.fill.solid(); out.fill.fore_color.rgb = RGBColor(0x1D, 0x2A, 0x44); out.line.color.rgb = ACCENT
out.text_frame.text = "严重度\n+ 来源\n(deep/stack/qwen)"
for p in out.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(14); r.font.color.rgb = WHITE; r.font.name = "微软雅黑"
for y in (2.7, 4.1, 5.5):
    arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(3.3), Inches(y), Inches(0.7), Inches(0.3))
    arr.fill.solid(); arr.fill.fore_color.rgb = ACCENT; arr.line.fill.background()
for x in (6.6, 9.8):
    arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(3.9), Inches(0.8), Inches(0.4))
    arr.fill.solid(); arr.fill.fore_color.rgb = ACCENT; arr.line.fill.background()

# 5 训练资产
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "训练资产")
table(s, 0.8, 1.6, 11.7, 4.6, [
    ["组件", "规模", "说明"],
    ["三路探针", "114", "38 元素 × CLIP/ResNet/DINOv2"],
    ["深度融合网络", "36", "每元素 30 轮，三路 gate + MLP"],
    ["特征堆叠", "36", "三路探针分数 → 逻辑回归"],
    ["联合 LoRA", "3 版", "12/class、20/class、50/class 对照"],
    ["部署配置", "38/38", "22 deep + 13 stack + 3 规则"],
], [3.2, 2.2, 6.3])

# 6 结果
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "质量结果")
table(s, 0.8, 1.6, 11.7, 4.4, [
    ["口径", "结果"],
    ["配置回归", "38/38"],
    ["33 融合元素部署（204 个样本）", "112/204 → 169/204"],
    ["全 38 元素部署（230 个样本）", "195/230"],
    ["外部日期复核", "4 升 3 平 0 降"],
    ["联合 LoRA（可选）", "31/35 开>关；守卫后 wildfire 4/4"],
], [5.6, 6.1])

# 7 演示
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "现场演示（基线 vs 融合）")
table(s, 0.8, 1.7, 11.7, 3.4, [
    ["元素", "真值", "基线", "融合", "来源"],
    ["gpm_nt", "heavy_rain", "moderate_rain", "heavy_rain", "deep"],
    ["coral_dhw", "alert1", "alert1", "alert1", "stack"],
    ["snowstorm", "moderate", "moderate", "moderate", "deep"],
    ["uvai_dust", "heavy", "heavy", "heavy", "deep"],
], [2.6, 2.6, 2.6, 2.6, 1.8])
text(s, 0.8, 5.4, 11.7, 0.9, "网页 http://127.0.0.1:8078/ → 选元素 → 上传 hold 图 → 勾选“启用融合” → 识别",
     16, RGBColor(0x9A, 0xB4, 0xD8))

# 8 边界
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "边界：特征级协同六次尝试")
bullets(s, 0.8, 1.6, 11.8, 5.2, [
    "拼接通道 token（随机初始化）→ 与全零/随机无差异",
    "向量 token + 多元素 LoRA → real ≈ zero ≈ random",
    "语义锚定软提示（文本嵌入 + 向量投影）→ 加向量掉分（coral 6/6→4/6）",
    "扩训 50/class（5006 步）→ 30/36 开>关，与旧版打平",
    "跨层注入（第 18/24 层 cross-attention）→ gate 学成≈0，real=zero=none",
    "冻结 LLM 只训前缀 K=16 → 无一致增益（uvai 更差）",
    "结论：当前数据规模下融合向量对基座是噪声；分数级协同是最稳方式",
], 18, WHITE, 10)

# 9 下一步
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
title(s, "下一步")
table(s, 0.8, 1.6, 11.7, 3.8, [
    ["优先级", "内容", "依赖"],
    ["高", "特征级协同：软提示 / 两阶段蒸馏再试", "单独实验预算"],
    ["中", "补 bloom heavy、green_tide 样本", "新数据"],
    ["中", "外部日期验证扩到全部元素", "数据获取"],
    ["低", "joint 作为可选能力，不进默认部署", "—"],
], [1.6, 6.8, 3.3])

# 10 结尾
s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s)
text(s, 0.9, 2.6, 11.5, 1.0, "谢谢，欢迎提问", 40, WHITE, True)
text(s, 0.9, 4.0, 11.5, 0.8, "复现入口：v2_交付说明.md · 演示说明.md · 附件三", 18,
     RGBColor(0x9A, 0xB4, 0xD8))

prs.save(r"C:\vlm-fusion\docs\汇报幻灯片_v2.pptx")
print("saved docs/汇报幻灯片_v2.pptx", len(prs.slides), "slides")
