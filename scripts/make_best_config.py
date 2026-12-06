# -*- coding: utf-8 -*-
"""逐元素取优：旧 deep / 原门控 / 调优门控，按验证集准确率选。"""
import glob
import json
import os
import sys

import yaml

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\vlm-fusion\configs\fusion_best.yaml"
OUT = r"C:\vlm-fusion\configs\fusion_best.yaml"
DOCS = r"C:\vlm-fusion\docs"


def acc(prefix):
    out = {}
    for p in glob.glob(os.path.join(DOCS, prefix + "_*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
            out[str(d["element"])] = float(d.get("val_acc") or 0.0)
        except Exception:
            continue
    return out


old, gate, tuned = acc("deep"), acc("gate"), acc("gate_tuned")
cfg = yaml.safe_load(open(BASE, encoding="utf-8"))
stat = {"tuned": 0, "gate": 0, "old": 0, "keep": 0}
for el, c in cfg.items():
    if not isinstance(c, dict) or not c.get("enabled"):
        continue
    if ((c.get("fusion") or {}).get("mode") or []) != ["deep"]:
        stat["keep"] += 1
        continue
    cands = []
    if os.path.exists(os.path.join(r"C:\vlm-fusion\outputs\fusion_nets_gate_tuned", el + "_deep.pt")):
        cands.append(("tuned", tuned.get(el, -1), "outputs/fusion_nets_gate_tuned/%s_deep.pt" % el))
    if os.path.exists(os.path.join(r"C:\vlm-fusion\outputs\fusion_nets_gate", el + "_deep.pt")):
        cands.append(("gate", gate.get(el, -1), "outputs/fusion_nets_gate/%s_deep.pt" % el))
    if os.path.exists(os.path.join(r"C:\vlm-fusion\outputs\fusion_nets", el + "_deep.pt")):
        cands.append(("old", old.get(el, -1), "outputs/fusion_nets/%s_deep.pt" % el))
    if not cands:
        stat["keep"] += 1
        continue
    kind, _, path = max(cands, key=lambda x: x[1])
    c["fusion"]["net"] = path
    stat[kind] += 1

open(OUT, "w", encoding="utf-8").write(
    "# 逐元素取优：旧 deep / 原门控 / 调优门控\n" +
    yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
print("best config ->", OUT, stat)
