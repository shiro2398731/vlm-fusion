# -*- coding: utf-8 -*-
"""检查门控权重分布：是否退化/均匀；输出每元素各路均值与熵。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import yaml

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor
from fusion.net import DeepFusion

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
OUT = r"C:\vlm-fusion\docs\gate_weight_stats.json"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
N = 60


def main():
    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
    out = []
    for el, c in cfg.items():
        if not isinstance(c, dict) or not c.get("enabled"):
            continue
        fc = c.get("fusion") or {}
        if (fc.get("mode") or []) != ["deep"]:
            continue
        ck = torch.load(fc["net"], map_location="cpu")
        net = DeepFusion(ck["dims"], len(ck["labels"]), hidden=int(ck.get("hidden", 256)),
                         phys_dim=int(ck.get("phys_dim", 0) or 0),
                         gate_mode=ck.get("gate_mode", "none"),
                         gate_temp=ck.get("gate_temp", 1.0))
        net.load_state_dict(ck["state"])
        net.eval()
        p = os.path.join(LF, "train_%s_json_val.json" % el)
        if not os.path.exists(p):
            continue
        rows = [r for r in json.load(open(p, encoding="utf-8"))
                if os.path.exists(r.get("image") or (r.get("images") or [""])[0])][:N]
        if not rows:
            continue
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
            vals = np.zeros((len(rows), len(fields) + 1), dtype=np.float32)
            mu = np.asarray(ck.get("phys_mu") or [0.0] * len(fields), dtype=np.float32)
            sd = np.asarray(ck.get("phys_sd") or [1.0] * len(fields), dtype=np.float32)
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
        ent = float((-(w * np.log(w + 1e-8)).sum(1)).mean() / np.log(w.shape[1]))
        std = float(w.std(0).mean())
        flag = "uniform" if std < 0.02 else ("collapsed" if mean.max() > 0.9 else "ok")
        print("%-18s mean=%s std=%.3f ent=%.2f %s"
              % (el, [round(float(x), 2) for x in mean], std, ent, flag), flush=True)
        out.append({"element": el, "mean": [round(float(x), 3) for x in mean],
                    "weight_std": round(std, 4), "norm_entropy": round(ent, 4),
                    "flag": flag, "n": len(rows)})
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT, len(out), flush=True)


if __name__ == "__main__":
    main()
