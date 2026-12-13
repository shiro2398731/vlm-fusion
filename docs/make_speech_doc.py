# -*- coding: utf-8 -*-
"""生成课题描述汇报讲稿（匹配最终 3 页版）。"""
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
zh(p.add_run("2026-12-14 · 约 3 分钟 · 3 页 PPT"), 9, False, RGBColor(0x66, 0x66, 0x66))

zh(doc.add_paragraph().add_run(""), 6)

def h1(text):
    p = doc.add_heading("", level=1)
    zh(p.add_run(text), 14, True)


def h2(text):
    p = doc.add_paragraph()
    zh(p.add_run(text), 11, True)


def body(text, size=10.5):
    p = doc.add_paragraph()
    zh(p.add_run(text), size)


h1("一、逐页讲稿")
h2("第 1 页 · 题目（约 20 秒）")
body("各位老师好，我汇报的课题是《基于多源遥感数据的自然灾害轻量化视觉语言模型识别方法的设计与实现》。"
     "目标是让一个轻量化视觉语言模型，读懂多源卫星遥感数据，识别多类自然灾害及其前兆，并给出可核对、可复现的判读结果。")

h2("第 2 页 · 背景（约 60 秒）")
body("遥感灾害监测的输入是多源的：光学看反射率，热红外看亮温，微波看介电与散射，重力看等效水高，"
     "测高看海面高度，空间天气看射线通量与地磁指数。不同源的物理量量纲、动态范围、空间分辨率差异很大，"
     "直接送进通用视觉模型，模型读不出颜色背后的数值含义；人工判读又依赖经验，难以批量复现。")
body("我的思路是：每个元素先明确一个物理量，渲染成带固定色标的指数图，由同一个视觉语言模型读出是否发生、"
     "强度与判据；判读结果经离线逆地理编码定位到行政区，再交给大语言模型生成防灾与抗灾建议。"
     "这样判读依据可核对、流程可复现，新增数据源只需新增渲染器与挂件。")
body("目前主要解决两个问题：一是模型在渲染指数图上的判读能力；二是从原始卫星影像产品出发的完整链路可行性。"
     "前者已有系统实验，后者在持续推进，目前不把阶段性结果表述为最终结论。")

h2("第 3 页 · 技术路线（约 80 秒，重点）")
body("整条链路是：原始数据 → 渲染 → 并发特征 → 信息融合层 → 基座 → 逆地理编码 → LLM 评估。")
body("原始数据是原始卫星影像，常见格式有 GeoTIFF、NetCDF、HDF5、Sentinel SAFE、GRIB、JPEG2000，"
     "也有矢量（Shapefile/GeoJSON）和表格（CSV）。我们不直接把原始格式喂模型，而是先渲染成带固定色标的指数图。")
body("渲染之后抽三路并发特征：语义、视觉、数值。信息融合层里做自适应加权和门控：按样本分配三路权重，"
     "用熵和均衡约束防止退化成单路，再送进 Qwen3-VL-4B 基座；图像和分数文本一起判读。"
     "逆地理编码把经纬度映射到行政区或海域，补空间上下文；最后由 LLM 汇总成灾种、强度、判据和置信度，"
     "输出结构化 JSON，并生成防灾建议。")

h1("二、可能被问到的问题")
qa = [
    ("原始数据一般是什么格式？",
     "影像类：GeoTIFF、NetCDF、HDF5、Sentinel SAFE、GRIB、JPEG2000；矢量类：Shapefile、GeoJSON、GeoPackage；"
     "表格类：CSV、Parquet、Excel。统一先渲染成指数图，再抽数值统计量。"),
    ("为什么要渲染成指数图，而不直接喂原始影像？",
     "不同源的物理量量纲和动态范围差异大，通用视觉模型读不出数值含义；固定色标渲染后，颜色和数值一一对应，判读依据可核对、可复现。"),
    ("28 类还是 38 类元素？",
     "工程上覆盖 38 个元素：22 个深度融合、13 个特征堆叠、3 个规则；课题汇报里重点讲方法链路，不逐个展开。"),
    ("自适应加权怎么做？",
     "每路特征投影到 256 维，门控 MLP 按样本输出三路权重；加权拼接后进分类头，损失里加权重熵和均衡约束，避免门控塌到单路。"),
    ("现在做到什么程度？",
     "部署口径 230 张到 206；4 张/类 408/445，6 张/类 603/651。检索式附录有正向信号，但仍是可选、默认关。"),
    ("哪些还没做成？",
     "水华 heavy 和绿潮 clean_water 受数据限制，先封存；向量直接进基座六轮都没稳定增益，写进边界文档。"),
    ("逆地理编码和 LLM 建议怎么衔接？",
     "判读结果先离线定位到行政区/海域，再把灾种、强度、位置一起交给 LLM 生成防灾与抗灾建议。"),
]
for q, a in qa:
    h2("Q：" + q)
    body("A：" + a, 10)

h1("三、答辩口径")
for n in [
    "不把“可选实验”说成“已上线”：检索式附录默认关。",
    "不把“同分布验证”说成“泛化准确率”：日期独立结果单列。",
    "不说“向量已经进基座”：目前进基座的是分数文本。",
    "阶段性结果不表述为最终结论，负结果也在文档里。",
]:
    p = doc.add_paragraph(style="List Bullet")
    zh(p.add_run(n), 10.5)

h1("四、如被问到进度（备用，不占正片）")
body("8 周安排：W1–W2 元素体系与数据；W3–W4 并发特征与融合层；W5 物理强度与 API；"
     "W6 扩测与日期独立验证；W7 论文图表；W8 答辩材料。每个阶段都有可交付物。", 10)

out = r"C:\vlmdisaster\v2交付\文档\课题描述_讲稿备忘.docx"
doc.save(out)
print("saved", out)
