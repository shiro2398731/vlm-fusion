# -*- coding: utf-8 -*-
"""绿潮独立日期集训练/复评：train_green_tide_hold_json → 独立 val。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor
from fusion.net import DeepFusion

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 60
EL = "green_tide"


def load(suffix):
    p = os.path.join(LF, "train_green_tide_hold_json%s.json" % suffix)
    return [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]


def embed(rows):
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, EL + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, EL + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, EL + "_dinov2_probe.joblib")),
    }
    for e in ex.values():
        e.load()
    xs = [[], [], []]
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, (name, e) in enumerate(ex.items()):
            b = e.extract(FeatureBundle(element=EL, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
    return [torch.stack(x) for x in xs]


if __name__ == "__main__":
    tr, va = load(""), load("_val")
    Xtr, Xva = embed(tr), embed(va)
    labels = sorted({r["label"] for r in tr} | {r["label"] for r in va})
    idx = {l: i for i, l in enumerate(labels)}
    ytr = torch.tensor([idx[r["label"]] for r in tr]).to(DEV)
    yva = torch.tensor([idx[r["label"]] for r in va]).to(DEV)
    Xtr = [x.to(DEV) for x in Xtr]
    Xva = [x.to(DEV) for x in Xva]
    net = DeepFusion([x.shape[1] for x in Xtr], len(labels), gate_mode="dynamic").to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best = 0.0
    for ep in range(EPOCHS):
        net.train()
        opt.zero_grad()
        logits, _ = net(Xtr)
        loss = lossf(logits, ytr)
        w = net.gate_weights(Xtr)
        loss = loss - 0.02 * (-(w * torch.log(w + 1e-8)).sum(1).mean()) + 0.1 * w.mean(0).var()
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == EPOCHS - 1:
            net.eval()
            with torch.no_grad():
                logits, _ = net(Xva)
                pred = logits.argmax(1)
                acc = float((pred == yva).float().mean()) * 100
                if acc >= best:
                    best = acc
                    best_pred = pred.cpu().numpy()
    per = {}
    for p, y in zip(best_pred, yva.cpu().numpy()):
        per.setdefault(labels[y], [0, 0])
        per[labels[y]][1] += 1
        per[labels[y]][0] += int(p == y)
    print("green_tide hold-trained acc %.1f%% n=%d" % (best, len(va)), flush=True)
    for k, (ok, tot) in sorted(per.items()):
        print("  %-12s %d/%d" % (k, ok, tot), flush=True)
