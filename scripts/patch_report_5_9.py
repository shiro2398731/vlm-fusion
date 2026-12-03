# -*- coding: utf-8 -*-
"""只修改阶段性报告里的 5~9 号问题（不动其它文字）。"""
import os
import shutil
import sys

from docx import Document

SRC = r"C:\vlmdisaster\v2交付\文档\阶段性报告.docx"
TMP = SRC + ".tmp.docx"


def set_para(par, text):
    """保留第一段 run 的格式，替换整段文字。"""
    if not par.runs:
        par.add_run(text)
        return
    par.runs[0].text = text
    for r in par.runs[1:]:
        r.text = ""


d = Document(SRC)

# 5) 3.1 解释 204 与 230 两个口径
set_para(d.paragraphs[22],
         "验证集按类别均衡抽取：每个元素每个类别取 2 张渲染图。204 是原 33 元素融合配置的对比口径"
         "（用于与 v1 同元素比较），最终 38 元素配置为 230 个测试样本。"
         "指标为“判断的强度等级与标注一致”的比例。")

# 7) 2.3 训练规模的比较口径
set_para(d.paragraphs[16],
         "联合 LoRA 训练了三个规模；在可比较的 35 元素口径下，每类 12 张、1 轮的版本融合生效最多（31 个），"
         "交付版本采用它：")

# 8) 3.3 强度赋分说明
set_para(d.paragraphs[26],
         "融合层原本只输出各等级的概率，现增加了一个连续强度值：把各等级按由轻到重赋分"
         "（最轻档为 0，最重档为 90 以上），用概率加权求期望，得到 0–100 的强度值，"
         "再按 20 分一档分成五档。该值随接口返回，字段为 `intensity` 和 `intensity_band`。")

# 9) 问题一补一句 50 张/类的实测
set_para(d.paragraphs[32],
         d.paragraphs[32].text +
         "；目前每类加到 50 张仍与 12 张版持平（30/36），说明这一量级的增量没有出现，"
         "需要更大规模或换注入方式。")

# 6) 3.2 表中给“全 38 元素”的 v1 补 138
tbl = d.tables[2]
for row in tbl.rows:
    if row.cells[0].text.strip().startswith("全 38"):
        row.cells[2].text = "138"

d.save(TMP)
try:
    shutil.move(TMP, SRC)
    print("REPLACED", SRC)
except Exception as e:
    dst = r"C:\vlmdisaster\v2交付\文档\阶段性报告_修改5-9.docx"
    shutil.move(TMP, dst)
    print("LOCKED, saved to", dst, "|", type(e).__name__)

# 复核
d2 = Document(SRC if os.path.exists(SRC) else dst)
for i in (16, 22, 26, 32):
    print(i, d2.paragraphs[i].text[:80])
for row in d2.tables[2].rows:
    print(" | ".join(c.text.strip() for c in row.cells))
