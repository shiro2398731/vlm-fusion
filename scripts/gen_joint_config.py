# -*- coding: utf-8 -*-
"""按 joint 评估 vs deep val 自动生成 joint 可选配置（fusion_joint.yaml）。"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOCS = r"C:\vlm-fusion\docs"
EV = r"C:\vlm-fusion\outputs\lora_multi_element_eval_all.json"
OUT_CFG = r"C:\vlm-fusion\configs\fusion_joint.yaml"
OUT_MD = os.path.join(DOCS, "joint_compare.md")

ev = json.load(open(EV, encoding="utf-8")) if os.path.exists(EV) else {}
deep = {}
for f in glob.glob(os.path.join(DOCS, "deep_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    deep[j["element"]] = j.get("val_acc")

rows = []
for el, r in ev.items():
    if not r.get("n"):
        continue
    joint = 100.0 * r["fusion_on"] / r["n"]
    d = deep.get(el)
    if d is None:
        continue
    rows.append((el, joint, d))
rows.sort(key=lambda x: -(x[1] - x[2]))

lines = ["# joint vs deep（可选配置依据）", "",
         "| 元素 | joint | deep val | 差 | 入可选配置 |", "|---|--:|--:|--:|:--:|"]
entries = []
for el, j, d in rows:
    take = j >= d - 1.0
    if take:
        entries.append(el)
    lines.append("| %s | %.1f%% | %.1f%% | %+.1f | %s |" % (
        el, j, d, j - d, "是" if take else "否"))
lines += ["", "joint 不低于 deep-1.0 的元素写入 fusion_joint.yaml（共 %d 个）。" % len(entries)]
open(OUT_MD, "w", encoding="utf-8").write("\n".join(lines))

cfg = ["# 自动生成：joint 可选配置（按 joint 评估 vs deep val 择优）",
       "# 需要 serve 支持 joint adapter（outputs/lora_multi_element）", ""]
for el in entries:
    cfg += ["%s:" % el,
            "  enabled: true",
            "  fusion:",
            "    mode: [joint]",
            "    net: outputs/fusion_nets/%s_deep.pt" % el,
            "    guard_tau: 0.9",
            ""]
open(OUT_CFG, "w", encoding="utf-8").write("\n".join(cfg))
print("elements", len(entries), "->", OUT_CFG)
print("table", OUT_MD)
