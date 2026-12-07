# -*- coding: utf-8 -*-
"""检查指定目录下门控网在验证集上的权重分布。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor
from fusion.net import DeepFusion

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
DIR = sys.argv[1]
ELS = sys.argv[2:]
N = 60


def check(el):
    ck = torch.load(os.path.join(DIR, el + "_deep.pt"), map_location="cpu")
    net = DeepFusion(ck["dims"], len(ck["labels"]), hidden=int(ck.get("hidden", 256)),
                     phys_dim=int(ck.get("phys_dim", 0) or 0),
                     gate_mode=ck.get("gate_mode", "none"),
                     gate_temp=ck.get("gate_temp", 1.0))
    net.load_state_dict(ck["state"])
    net.eval()
    rows = [r for r in json.load(open(os.path.join(LF, "train_%s_json_val.json" % el),
                                     encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])][:N]
    ex = {}
    for name in ("clip", "resnet", "dino"):
        cls = {"clip": ClipProbeExtractor, "resnet": ResNetProbeExtractor,
               "dino": DinoProbeExtractor}[name]
        e = cls(probe_path=ck["paths"][name])
        e.load()
        ex[name] = e
    xs = [[], [], []]
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, name in enumerate(("clip", "resnet", "dino")):
            b = ex[name].extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
    xs = [torch.stack(x) for x in xs]
    fields = ck.get("phys_fields") or []
    phys = None
    if ck.get("phys_dim"):
        vals = np.zeros((len(rows), len(fields) + 1), np.float32)
        mu = np.asarray(ck.get("phys_mu") or [0.0] * len(fields), np.float32)
        sd = np.asarray(ck.get("phys_sd") or [1.0] * len(fields), np.float32)
        sd = np.where(sd > 1e-6, sd, 1.0)
        for j, r in enumerate(rows):
            has = 0.0
            for i, f in enumerate(fields):
                try:
                    vals[j, i] = (float(r.get(f)) - mu[i]) / sd[i]
                    has = 1.0
                except (TypeError, ValueError):
                    pass
            vals[j, -1] = has
        phys = torch.tensor(vals)
    with torch.no_grad():
        w = net.gate_weights(xs, phys).numpy()
    mean = w.mean(0)
    std = float(w.std(0).mean())
    print("%-20s mean=%s std=%.3f" % (el, [round(float(x), 2) for x in mean], std), flush=True)


for el in ELS:
    try:
        check(el)
    except Exception as e:
        print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
