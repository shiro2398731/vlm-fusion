# -*- coding: utf-8 -*-
"""生成汇报前检查清单。"""
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

doc = Document()
normal = doc.styles["Normal"]
normal.font.name = "微软雅黑"
normal.font.size = Pt(10.5)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")


def zh(run, size=10.5, bold=False):
    run.font.name = "微软雅黑"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    run.font.size = Pt(size)
    run.font.bold = bold


zh(doc.add_heading("", level=0).add_run("汇报前检查清单"), 20, True)
p = doc.add_paragraph()
zh(p.add_run("2026-12-14 · 课题描述汇报"), 9)

doc.add_paragraph()
zh(doc.add_paragraph().add_run("一、文件"), 13, True)
for t in [
    "PPT：1111.pptx（3 页，最终版）",
    "PDF 备份：课题描述_汇报.pdf",
    "讲稿：课题描述_讲稿备忘.docx / .pdf",
    "确认三份文件在同一个文件夹，U 盘/网盘各一份",
]:
    zh(doc.add_paragraph(style="List Bullet").add_run(t))

zh(doc.add_paragraph().add_run("二、前一晚"), 13, True)
for t in [
    "电脑充电，关闭自动更新与休眠",
    "用 PDF 或 PPT 放映模式完整过一遍，确认字体、动画、比例（16:9）",
    "把讲稿读一遍并计时：目标 3 分钟，最多 4 分钟",
    "确认教室投影接口（HDMI/Type-C）与转接头",
]:
    zh(doc.add_paragraph(style="List Bullet").add_run(t))

zh(doc.add_paragraph().add_run("三、当天"), 13, True)
for t in [
    "提前 10 分钟到场，插电、切投影、试翻页",
    "打开 PDF 备份放在桌面，PPT 打不开时直接用 PDF",
    "翻页笔/键盘翻页确认；关闭微信、邮件通知",
    "开场先报题目，再给一句结论：让模型读懂多源遥感，判读可核对、可复现",
]:
    zh(doc.add_paragraph(style="List Bullet").add_run(t))

zh(doc.add_paragraph().add_run("四、时间控制（3 分钟）"), 13, True)
for t in [
    "第 1 页题目：20 秒",
    "第 2 页背景：60 秒（多源差异 → 渲染指数图 → 两个待解决问题）",
    "第 3 页技术路线：80 秒（原始数据 → 渲染 → 并发特征 → 信息融合层 → 基座 → 逆地理 → LLM）",
    "留 20 秒缓冲，不逐字念 PPT",
]:
    zh(doc.add_paragraph(style="List Bullet").add_run(t))

zh(doc.add_paragraph().add_run("五、Q&A 三条口径"), 13, True)
for t in [
    "原始数据格式：GeoTIFF / NetCDF / HDF5 / SAFE / GRIB / JPEG2000，加矢量与 CSV；统一渲染后再入模",
    "做成的：230 口径 206；4 张/类 408/445；6 张/类 603/651",
    "没做成的：水华 heavy、绿潮 clean 封存；向量直接进基座不成立；检索附录可选、默认关",
]:
    zh(doc.add_paragraph(style="List Bullet").add_run(t))

out = r"C:\vlmdisaster\v2交付\文档\汇报前检查清单.docx"
doc.save(out)
print("saved", out)
