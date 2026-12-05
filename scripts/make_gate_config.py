# -*- coding: utf-8 -*-
"""根据 fusion_nets_gate 里已有的网络，生成 fusion_gate.yaml。"""
import glob
import os
import sys

import yaml

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = r"C:\vlm-fusion\configs\fusion_best.yaml"
OUT = r"C:\vlm-fusion\configs\fusion_gate.yaml"
NETS = r"C:\vlm-fusion\outputs\fusion_nets_gate"

cfg = yaml.safe_load(open(BASE, encoding="utf-8"))
have = {os.path.basename(p)[:-8] for p in glob.glob(os.path.join(NETS, "*_deep.pt"))}
n = 0
for el in cfg:
    if el in have and isinstance(cfg[el], dict) and cfg[el].get("enabled"):
        cfg[el]["fusion"] = dict(cfg[el].get("fusion") or {})
        cfg[el]["fusion"]["mode"] = ["deep"]
        cfg[el]["fusion"]["net"] = "outputs/fusion_nets_gate/%s_deep.pt" % el
        cfg[el]["fusion"]["tau"] = cfg[el]["fusion"].get("tau", 0.6)
        n += 1
open(OUT, "w", encoding="utf-8").write("# 门控版配置（物理特征 + 自适应门控）\n" +
                                       yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
print("gate elements", n, "->", OUT)
