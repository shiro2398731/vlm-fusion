# -*- coding: utf-8 -*-
"""汇总全元素联合训练结果：fusion on/off vs baseline/deep。"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = r"C:\vlm-fusion\outputs\four_groups"
DOCS = r"C:\vlm-fusion\docs"
LOG = r"C:\vlm-fusion\outputs\lora_multi_element_log.json"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"

base = {}
for f in glob.glob(os.path.join(D, "*_baseline.json")):
    base[os.path.basename(f)[:-len("_baseline.json")]] = json.load(open(f, encoding="utf-8"))
deep = {}
for f in glob.glob(os.path.join(DOCS, "deep_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    deep[j["element"]] = j.get("val_acc")
import yaml
cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
mode = {el: ((c.get("fusion") or {}).get("mode") or ["-"])[0] if isinstance(c, dict) else "-"
        for el, c in cfg.items()}

j = json.load(open(LOG, encoding="utf-8"))
ev = j.get("eval", {})
rows = []
for el, r in ev.items():
    b = base.get(el) or {}
    n = b.get("n") or 0
    bl = 100.0 * b.get("sev_ok", 0) / n if n else None
    rows.append((el, r.get("fusion_on"), r.get("fusion_off"), r.get("n"), bl,
                 deep.get(el), mode.get(el, "-")))
rows.sort(key=lambda x: -((x[1] or 0) - (x[2] or 0)))

lines = ["# 全元素联合训练结果", "",
         "训练样本 %d，步数 %d。" % (j.get("train_n"), j.get("steps")), "",
         "| 元素 | 融合开 | 融合关 | n | baseline | deep val | 当前配置 |",
         "|---|--:|--:|--:|--:|--:|:--:|"]
on_ge = on_gt = 0
for el, on, off, n, bl, dp, md in rows:
    if on is not None and off is not None and on > off:
        on_gt += 1
    if on is not None and bl is not None and on * 100.0 / max(n, 1) >= bl - 0.01:
        on_ge += 1
    lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
        el, on, off, n,
        ("%.1f%%" % bl) if bl is not None else "-",
        ("%.1f%%" % dp) if dp is not None else "-", md))
lines += ["", "融合开 > 融合关：%d/%d；融合开 ≥ baseline：%d/%d。" % (
    on_gt, len(rows), on_ge, len(rows))]
open(os.path.join(DOCS, "multi_element_all.md"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[-3:]))
print("wrote docs/multi_element_all.md")
