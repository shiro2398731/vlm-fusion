# -*- coding: utf-8 -*-
"""绿潮 clean_water 补样本对比：基线 vs 补样本网。"""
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
HOLD = r"C:\vlm-fusion\outputs\green_tide_clean_holdout.json"
BASE = r"C:\vlm-fusion\outputs\fusion_nets_gate\green_tide_deep.pt"
NEW = r"C:\vlm-fusion\outputs\fusion_nets_gate_gt_multi\green_tide_deep.pt"


def predict(net_path, rows):
    ck = torch.load(net_path, map_location="cpu")
    labels = [str(x) for x in ck["labels"]]
    net = DeepFusion(ck["dims"], len(labels), hidden=int(ck.get("hidden", 256)),
                     phys_dim=int(ck.get("phys_dim", 0) or 0),
                     gate_mode=ck.get("gate_mode", "none"),
                     gate_temp=ck.get("gate_temp", 1.0))
    net.load_state_dict(ck["state"])
    net.eval()
    ex = {}
    for name in ("clip", "resnet", "dino"):
        cls = {"clip": ClipProbeExtractor, "resnet": ResNetProbeExtractor,
               "dino": DinoProbeExtractor}[name]
        e = cls(probe_path=ck["paths"][name])
        e.load()
        ex[name] = e
    fields = ck.get("phys_fields") or []
    mu = np.asarray(ck.get("phys_mu") or [0.0] * len(fields), dtype=np.float32)
    sd = np.asarray(ck.get("phys_sd") or [1.0] * len(fields), dtype=np.float32)
    sd = np.where(sd > 1e-6, sd, 1.0)
    out = []
    for r in rows:
        img = r["image"]
        if not os.path.isabs(img):
            img = os.path.join(r"C:\vlmdisaster\datasets\01_optical_vnir\green_tide\images", img)
        xs = []
        for name in ("clip", "resnet", "dino"):
            e = ex[name]
            b = e.extract(FeatureBundle(element="green_tide", image_path=img), labels=e.labels_probe)
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
        phys = None
        if ck.get("phys_dim"):
            vals, has = [], 0.0
            for i, f in enumerate(fields):
                try:
                    vals.append((float(r.get(f)) - float(mu[i])) / float(sd[i]))
                    has = 1.0
                except (TypeError, ValueError):
                    vals.append(0.0)
            vals.append(has)
            phys = torch.tensor([vals], dtype=torch.float32)
        with torch.no_grad():
            probs = net.predict_proba(xs, phys)[0].tolist()
        out.append((labels[int(np.argmax(probs))], r.get("label")))
    return out


def report(tag, pairs):
    n = len(pairs)
    acc = sum(1 for p, y in pairs if p == y) / n if n else 0
    clean = [x for x in pairs if x[1] == "clean_water"]
    hit = sum(1 for p, y in clean if p == "clean_water")
    gt = [x for x in pairs if x[1] == "green_tide"]
    ghit = sum(1 for p, y in gt if p == "green_tide")
    print("%-22s n=%d acc=%.1f%% clean %d/%d green_tide %d/%d"
          % (tag, n, acc * 100, hit, len(clean), ghit, len(gt)), flush=True)


if __name__ == "__main__":
    val = json.load(open(os.path.join(LF, "train_green_tide_json_val.json"), encoding="utf-8"))
    hold = json.load(open(HOLD, encoding="utf-8"))
    for tag, p in (("baseline", BASE), ("clean-supp", NEW)):
        report(tag + "/val", predict(p, val))
        report(tag + "/holdout", predict(p, hold))
