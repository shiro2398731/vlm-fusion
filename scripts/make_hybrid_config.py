# -*- coding: utf-8 -*-
"""逐元素择优：旧 deep 网络 vs 门控网络，按验证集准确率选，生成 fusion_hybrid.yaml。"""
import glob
import json
import os
import sys

import yaml

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\vlm-fusion\configs\fusion_best.yaml"
OUT = r"C:\vlm-fusion\configs\fusion_hybrid.yaml"
DOCS = r"C:\vlm-fusion\docs"


def acc(prefix):
    out = {}
    for p in glob.glob(os.path.join(DOCS, prefix + "_*.json")):
        try:
            d = json.load(open(p, encoding="utf-8"))
            out[d["element"]] = float(d.get("val_acc") or 0.0)
        except Exception:
            continue
    return out


old, new = acc("deep"), acc("gate")
cfg = yaml.safe_load(open(BASE, encoding="utf-8"))
stats = {"gate": 0, "old": 0, "keep": 0}
for el, c in cfg.items():
    if not isinstance(c, dict) or not c.get("enabled"):
        continue
    mode = ((c.get("fusion") or {}).get("mode") or [])
    if mode != ["deep"]:
        stats["keep"] += 1
        continue
    net_old = os.path.join(r"C:\vlm-fusion\outputs\fusion_nets", el + "_deep.pt")
    net_new = os.path.join(r"C:\vlm-fusion\outputs\fusion_nets_gate", el + "_deep.pt")
    a_old, a_new = old.get(el, -1), new.get(el, -1)
    if os.path.exists(net_new) and a_new >= a_old:
        c["fusion"]["net"] = "outputs/fusion_nets_gate/%s_deep.pt" % el
        stats["gate"] += 1
    elif os.path.exists(net_old):
        c["fusion"]["net"] = "outputs/fusion_nets/%s_deep.pt" % el
        stats["old"] += 1

open(OUT, "w", encoding="utf-8").write(
    "# 逐元素择优：旧 deep / 门控网络按验证集选\n" +
    yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
print("hybrid written:", OUT, stats)
