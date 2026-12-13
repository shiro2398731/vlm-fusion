# -*- coding: utf-8 -*-
"""生成课题描述汇报的讲稿与备忘（一页半）。"""
from docx import Document
from docx.shared import Pt, RGBColor
from docx.oxml.ns import qn


def zh(run, size=10.5, bold=False, color=None):
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = color


doc = Document()
normal = doc.styles["Normal"]
normal.font.name = "微软雅黑"
normal.font.size = Pt(10.5)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

h = doc.add_heading("", level=0)
zh(h.add_run("课题描述汇报 · 讲稿与备忘"), 20, True)
p = doc.add_paragraph()
zh(p.add_run("2026-12-14 · 约 4 分钟 · 4 页 PPT"), 9, False, RGBColor(0x66, 0x66, 0x66))

doc.add_heading("", level=1)
zh(doc.paragraphs[-1].add_run("一、逐页讲稿"), 14, True)

sections = [
    ("第 1 页 · 题目（约 20 秒）",
     "各位老师好，我汇报的课题是《多源遥感灾害元素智能识别与融合方法研究》。"
     "目标是做一套可配置框架，覆盖多类灾害元素，输出灾种、强度和判据，并保持物理可解释。"),
    ("第 2 页 · 背景（约 60 秒）",
     "现在灾害监测有两难：一是元素多，洪涝、干旱、热浪、火山、沙尘、海冰、水华、绿潮等 38 类；"
     "二是数据源杂，光学、热红外、SAR、微波、测高、空间天气都有，分辨率和物理量各不相同。"
     "过去是单元素单模型，重复建设、泛化差、评测口径也不统一。所以我想用一套框架统一起来，"
     "同时用物理指数和阈值保证判据可解释。"),
    ("第 3 页 · 技术路线（约 90 秒，重点）",
     "整条链路是：原始数据 → 渲染 → 并发特征 → 融合层 → 基座 → 逆地理编码 → 最终 LLM 评估。"
     "原始数据是原始卫星影像，常见格式有 GeoTIFF、NetCDF、HDF5、Sentinel SAFE、GRIB、JPEG2000，"
     "也有矢量（Shapefile/GeoJSON）和表格（CSV）。我们不直接把原始格式喂模型，而是先渲染成指数图，"
     "再抽语义、视觉、数值三路并发特征。融合层做大标题这件事，里面是自适应加权和门控：按样本分配三路权重，"
     "用熵和均衡约束防止退化成单路。之后进 Qwen3-VL-4B 基座，图像和分数文本一起判读；"
     "逆地理编码把经纬度映射到行政区或海域，补空间上下文；最后由 LLM 汇总成灾种、强度、判据和置信度，输出结构化 JSON。"),
    ("第 4 页 · 进度（约 40 秒）",
     "计划 8 周：W1–W2 元素体系和数据，W3–W4 并发特征与融合层，W5 物理强度和 API，"
     "W6 扩测与日期独立验证，W7 论文图表，W8 答辩材料。每个阶段都有可交付物，负结果也同步进文档。"),
]
for title, body in sections:
    p = doc.add_paragraph()
    zh(p.add_run(title), 11, True)
    p = doc.add_paragraph()
    zh(p.add_run(body), 10.5)

doc.add_heading("", level=1)
zh(doc.paragraphs[-1].add_run("二、可能被问到的问题"), 14, True)
qa = [
    ("原始数据一般是什么格式？",
     "影像类：GeoTIFF、NetCDF、HDF5、Sentinel SAFE、GRIB、JPEG2000；矢量类：Shapefile、GeoJSON、GeoPackage；"
     "表格类：CSV、Parquet、Excel。我们统一先渲染成指数图 PNG，再抽数值统计量入模。"),
    ("38 个元素怎么分？",
     "22 个深度融合（三路特征 + 门控），13 个特征堆叠（逻辑回归或门控），3 个规则（2 个 InSAR 规则 + 1 个耀斑）。"),
    ("自适应加权具体怎么做？",
     "每路特征先投影到 256 维，门控 MLP 按样本输出三路权重；加权拼接后进分类头。"
     "损失里加权重熵和均衡约束，避免门控塌到单路。230 口径从 195 提升到 206。"),
    ("V2、V3 的增量是什么？",
     "V1 是单元素单模型，195/230；V2 接逐样本门控和 stack 门控，到 206/230（445 是 408/445，660 是 603/651）；"
     "V3 试了补样本和向量直接注入，都没成立，检索式附录有 +55 的正向信号，但仍是可选、默认关。"),
    ("哪些没做成？",
     "水华 heavy 和绿潮 clean_water 受数据限制封存；向量直接进基座六轮都没稳定增益。这些负结果都写进了文档。"),
    ("逆地理编码有什么用？",
     "把经纬度映射到行政区或海域，给 LLM 补空间上下文，避免只凭图像判读。"),
]
for q, a in qa:
    p = doc.add_paragraph()
    zh(p.add_run("Q：" + q), 10.5, True)
    p = doc.add_paragraph()
    zh(p.add_run("A：" + a), 10)

doc.add_heading("", level=1)
zh(doc.paragraphs[-1].add_run("三、答辩口径"), 14, True)
notes = [
    "不把“可选实验”说成“已上线”：检索式附录默认关。",
    "不把“同分布验证”说成“泛化准确率”：日期独立结果单列。",
    "不说“向量已经进基座”：目前进基座的是分数文本。",
    "数据格式统一渲染后再入模，模型看到的不是原始文件。",
]
for n in notes:
    p = doc.add_paragraph(style="List Bullet")
    zh(p.add_run(n), 10.5)

out = r"C:\vlmdisaster\v2交付\文档\课题描述_讲稿备忘.docx"
doc.save(out)
print("saved", out)
