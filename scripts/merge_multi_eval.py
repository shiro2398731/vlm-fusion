# -*- coding: utf-8 -*-
"""合并全元素联合训练评估（22 + 13）并生成总表。"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import yaml

A = r"C:\vlm-fusion\outputs\lora_multi_element_eval.json"
B = r"C:\vlm-fusion\outputs\lora_multi_element_eval_extra.json"
OUTJ = r"C:\vlm-fusion\outputs\lora_multi_element_eval_all.json"
D = r"C:\vlm-fusion\outputs\four_groups"
DOCS = r"C:\vlm-fusion\docs"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"

ev = {}
for p in (A, B):
    if os.path.exists(p):
        ev.update(json.load(open(p, encoding="utf-8")))
base = {}
for f in glob.glob(os.path.join(D, "*_baseline.json")):
    base[os.path.basename(f)[:-len("_baseline.json")]] = json.load(open(f, encoding="utf-8"))
deep = {}
for f in glob.glob(os.path.join(DOCS, "deep_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    deep[j["element"]] = j.get("val_acc")
cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
mode = {el: ((c.get("fusion") or {}).get("mode") or ["-"])[0] if isinstance(c, dict) else "-"
        for el, c in cfg.items()}
nets = {os.path.basename(p)[:-8] for p in glob.glob(r"C:\vlm-fusion\outputs\fusion_nets\*_deep.pt")}
missing = sorted(nets - set(ev))

rows = []
for el, r in ev.items():
    b = base.get(el) or {}
    n0 = b.get("n") or 0
    bl = 100.0 * b.get("sev_ok", 0) / n0 if n0 else None
    rows.append((el, r["fusion_on"], r["fusion_off"], r["n"], bl, deep.get(el), mode.get(el, "-")))
rows.sort(key=lambda x: -((x[1] or 0) - (x[2] or 0)))

on_gt = sum(1 for r in rows if r[1] > r[2])
on_ge = sum(1 for r in rows if r[4] is not None and r[1] * 100.0 / r[3] >= r[4] - 0.01)
lines = ["# 全元素联合训练结果", "",
         "训练：36 元素、每类 12 张、1256 步、1 epoch，单个 LoRA r=8。",
         "评估：%d 个元素（每类 2 张），融合开/关消融。" % len(rows), "",
         "| 元素 | 融合开 | 融合关 | n | baseline | deep val | 当前配置 |",
         "|---|--:|--:|--:|--:|--:|:--:|"]
for el, on, off, n0, bl, dp, md in rows:
    lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
        el, on, off, n0,
        ("%.1f%%" % bl) if bl is not None else "-",
        ("%.1f%%" % dp) if dp is not None else "-", md))
lines += ["", "融合开 > 融合关：**%d/%d**；融合开 ≥ baseline：**%d/%d**。" % (
    on_gt, len(rows), on_ge, len(rows))]
if missing:
    lines.append("未评估：%s（权重已存在，可续跑）" % ", ".join(missing))
open(os.path.join(DOCS, "multi_element_all.md"), "w", encoding="utf-8").write("\n".join(lines))
json.dump(ev, open(OUTJ, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("elements", len(rows), "on>off", on_gt, "on>=baseline", on_ge, "missing", missing)
print("\n".join(lines[-3:]))
