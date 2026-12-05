# -*- coding: utf-8 -*-
"""合并强度回归结果，生成 markdown 表。"""
import json

base = json.load(open(r"C:\vlm-fusion\docs\intensity_all.json", encoding="utf-8"))
fix = json.load(open(r"C:\vlm-fusion\docs\intensity_fixed.json", encoding="utf-8"))
base.update(fix)

lines = [
    "# 强度回归结果（物理量百分位）",
    "",
    "方法：三路嵌入 → 标准化 → MLP(256) → 预测物理量在训练分布中的百分位（0–100）。"
    "验证集按训练分布标定。",
    "",
    "| 元素 | 物理量 | MAE | Spearman |",
    "|---|--:|--:|--:|",
]
rows = sorted(base.items(), key=lambda kv: -kv[1]["spearman"])
for k, v in rows:
    lines.append("| %s | %s | %.1f | %.2f |" % (k, v["field"], v["mae"], v["spearman"]))

rhos = sorted(v["spearman"] for v in base.values())
lines += [
    "",
    "- 元素数：%d" % len(rows),
    "- Spearman 中位数：%.2f" % rhos[len(rhos) // 2],
    "- rho≥0.8：%d/%d" % (sum(1 for x in rhos if x >= 0.8), len(rhos)),
    "",
    "## 说明",
    "",
    "1. 排序能力普遍可用（多数元素 Spearman ≥0.85），但部分元素绝对误差大，"
    "原因是验证集物理量分布与训练集偏移，需做分位校准或对数变换。",
    "2. 弱项：earthquake_def（0.52）、green_tide（0.57）、hurricane_opt（0.59），"
    "需要更合适的物理量或更多样本。",
    "3. gpm_nt 排序 rho=0.91 但 MAE=74，属于“排序对、标尺偏”，应做事后分位映射。",
]
open(r"C:\vlm-fusion\docs\intensity_results.md", "w", encoding="utf-8").write("\n".join(lines))
print("rows", len(rows), "median", rhos[len(rhos) // 2])
