# -*- coding: utf-8 -*-
"""从日志解析全元素联合训练评估结果（支持 partial）。"""
import glob, json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOG = r"C:\vlm-fusion\outputs\multi_all2.out.log"
D = r"C:\vlm-fusion\outputs\four_groups"
DOCS = r"C:\vlm-fusion\docs"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
OUT_JSON = r"C:\vlm-fusion\outputs\lora_multi_element_eval.json"

pat = re.compile(r"^(\S+)\s+fusion_on (\d+)/(\d+)\s+fusion_off (\d+)/(\d+)\s*$")
ev = {}
for line in open(LOG, encoding="utf-8", errors="replace"):
    m = pat.match(line.strip())
    if m:
        el, on, n, off, _ = m.groups()
        ev[el] = {"n": int(n), "fusion_on": int(on), "fusion_off": int(off)}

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

rows = []
for el, r in ev.items():
    b = base.get(el) or {}
    n0 = b.get("n") or 0
    bl = 100.0 * b.get("sev_ok", 0) / n0 if n0 else None
    rows.append((el, r["fusion_on"], r["fusion_off"], r["n"], bl, deep.get(el), mode.get(el, "-")))
rows.sort(key=lambda x: -((x[1] or 0) - (x[2] or 0)))

on_gt = sum(1 for r in rows if r[1] > r[2])
on_ge = sum(1 for r in rows if r[4] is not None and r[1] * 100.0 / r[3] >= r[4] - 0.01)
lines = ["# 全元素联合训练结果（%d/%d 元素已评估）" % (len(rows), 36), "",
         "| 元素 | 融合开 | 融合关 | n | baseline | deep val | 当前配置 |",
         "|---|--:|--:|--:|--:|--:|:--:|"]
for el, on, off, n0, bl, dp, md in rows:
    lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
        el, on, off, n0,
        ("%.1f%%" % bl) if bl is not None else "-",
        ("%.1f%%" % dp) if dp is not None else "-", md))
lines += ["", "融合开 > 融合关：%d/%d；融合开 ≥ baseline：%d/%d。" % (on_gt, len(rows), on_ge, len(rows))]
open(os.path.join(DOCS, "multi_element_all.md"), "w", encoding="utf-8").write("\n".join(lines))
json.dump(ev, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("elements", len(rows), "on>off", on_gt, "on>=baseline", on_ge)
print("\n".join(lines[-2:]))
