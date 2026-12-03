# -*- coding: utf-8 -*-
"""按“只改一句话”原则修正报告 6 处。"""
import shutil

from docx import Document

SRC = r"C:\vlmdisaster\v2交付\文档\阶段性报告.docx"
TMP = SRC + ".tmp.docx"

REPL = [
    # 1) 阶段目标：原始卫星数据图 → 指数渲染图（短语）
    ("原始卫星数据图", "指数渲染图"),
    # 2) 2.2 融合向量用途（一句）
    ("另有门控加权得到的融合向量，留给大模型侧使用。",
     "另有门控加权得到的融合向量，目前暂未接入大模型。"),
    # 3) 2.2 顺序 + 决策元素数量（两句调整）
    ("持平的元素也启用融合，保证所有元素都使用三路特征。配置生成时比较两种融合方式和原 v1 模型在验证集上的准确率，取最高者。最终 38 个元素全部启用融合：22 个用深度融合网络，13 个用特征堆叠，3 个用数值阈值规则。",
     "配置生成时比较两种融合方式和原 v1 模型在验证集上的准确率，取最高者。持平的元素也启用融合，保证所有元素都使用三路特征。最终 38 个元素全部启用融合：22 个用深度融合网络，13 个用特征堆叠，3 个用决策模式（2 个数值规则、1 个探针判级）。"),
    # 4) 2.4 融合开关（一句）
    ("HTTP 服务增加融合开关：带 `fusion=1` 时按配置执行融合，不带时保持 v1 行为。",
     "HTTP 服务增加融合开关：打开时按配置执行融合，关闭时保持 v1 行为。"),
    # 5) 结论首句（一句）
    ("视觉、语义、数值特征已落地，可训练融合层、大模型结合融合结果，38 个元素全部启用。",
     "视觉、语义特征已进入融合层，数值特征用于 3 个决策元素；融合层可训练、大模型结合融合结果，38 个元素全部启用。"),
]


def set_para(par, text):
    if not par.runs:
        par.add_run(text)
        return
    par.runs[0].text = text
    for r in par.runs[1:]:
        r.text = ""


d = Document(SRC)
hit = {k: False for k, _ in REPL}

for p in d.paragraphs:
    txt = p.text
    new = txt
    for a, b in REPL:
        if a in new:
            new = new.replace(a, b)
            hit[a] = True
    if new != txt:
        set_para(p, new)

d.save(TMP)
try:
    shutil.move(TMP, SRC)
    print("REPLACED")
except Exception:
    dst = SRC.replace(".docx", "_句改.docx")
    shutil.move(TMP, dst)
    print("LOCKED ->", dst)
print("hits:", {k[:12]: v for k, v in hit.items()})
