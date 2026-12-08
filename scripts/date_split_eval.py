# -*- coding: utf-8 -*-
"""按日期重划训练/验证，复评 1-2 个元素（不共享采集日期）。"""
import json
import os
import random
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
CAP = 800
EPOCHS = 60
ELS = ["coastal_sla", "snowstorm"]


def all_rows(el):
    rows = []
    for split in ("", "_val"):
        p = os.path.join(LF, "train_%s_json%s.json" % (el, split))
        if os.path.exists(p):
            rows += [r for r in json.load(open(p, encoding="utf-8"))
                     if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    return rows


def split_by_date(rows, val_frac=0.25):
    by_date = {}
    for r in rows:
        by_date.setdefault(str(r.get("stamp") or ""), []).append(r)
    dates = sorted(by_date)
    random.Random(42).shuffle(dates)
    n_val = max(1, int(len(dates) * val_frac))
    val_dates = set(dates[:n_val])
    tr = [r for r in rows if str(r.get("stamp") or "") not in val_dates]
    va = [r for r in rows if str(r.get("stamp") or "") in val_dates]
    return tr, va, len(val_dates), len(dates)


def embed(el, rows):
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in ex.values():
        e.load()
    xs = [[], [], []]
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, (name, e) in enumerate(ex.items()):
            b = e.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
    return [torch.stack(x) for x in xs]


def run(el):
    rows = all_rows(el)
    tr, va, nv, nd = split_by_date(rows)
    Xtr, Xva = embed(el, tr), embed(el, va)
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
                best = max(best, float((logits.argmax(1) == yva).float().mean()) * 100)
    print("%-16s date-disjoint acc %.1f%%  val_dates %d/%d  n_val %d" % (el, best, nv, nd, len(va)), flush=True)


if __name__ == "__main__":
    for el in ELS:
        try:
            run(el)
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
