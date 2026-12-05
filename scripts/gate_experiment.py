# -*- coding: utf-8 -*-
"""门控是否真正参与判级：concat 头 vs 门控加权头，同特征同数据对比。"""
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

VAL = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
CACHE = r"C:\vlm-fusion\outputs\gate_cache"
os.makedirs(CACHE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAP = 400
EPOCHS = 40

ELS = ["gpm_nt", "coral_dhw", "snowstorm"]


class DynGate(nn.Module):
    """按样本自适应门控：由三路特征拼接后生成逐样本权重。"""

    def __init__(self, dims, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            for d in dims])
        self.gate_net = nn.Sequential(nn.Linear(sum(dims), 64), nn.GELU(), nn.Linear(64, len(dims)))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))

    def forward(self, xs):
        hs = [p(x) for p, x in zip(self.paths, xs)]
        w = torch.softmax(self.gate_net(torch.cat(xs, dim=1)), dim=1)
        fused = sum(w[:, i:i + 1] * h for i, h in enumerate(hs))
        return self.head(fused), fused, w


class GatedHead(nn.Module):
    """只吃门控加权后的融合向量，让 gate 真正决定分类。"""

    def __init__(self, dims, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
            for d in dims])
        self.gate = nn.Parameter(torch.zeros(len(dims)))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))

    def forward(self, xs):
        hs = [p(x) for p, x in zip(self.paths, xs)]
        w = torch.softmax(self.gate, 0)
        fused = sum(wi * h for wi, h in zip(w, hs))
        return self.head(fused), fused, w


def load_rows(el, split):
    p = os.path.join(VAL, "train_%s_json%s.json" % (el, split))
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    cap, keep = {}, []
    for r in rows:
        lab = r.get("label")
        if cap.get(lab, 0) >= CAP:
            continue
        cap[lab] = cap.get(lab, 0) + 1
        keep.append(r)
    return keep


def features(el, rows):
    encs = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in encs.values():
        e.load()
    xs = [[], [], []]
    ys = []
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, (name, ex) in enumerate(encs.items()):
            b = ex.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
        ys.append(r.get("label"))
    return [torch.stack(x) for x in xs], ys


def train_eval(el, kind):
    cache = os.path.join(CACHE, el + ".pt")
    if os.path.exists(cache):
        d = torch.load(cache, map_location="cpu")
        Xtr, ytr_raw, Xva, yva_raw, labels = d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["labels"]
    else:
        Xtr, ytr_raw = features(el, load_rows(el, ""))
        Xva, yva_raw = features(el, load_rows(el, "_val"))
        labels = sorted(set(ytr_raw) | set(yva_raw))
        torch.save({"Xtr": Xtr, "ytr": ytr_raw, "Xva": Xva, "yva": yva_raw, "labels": labels}, cache)
    idx = {l: i for i, l in enumerate(labels)}
    ytr = torch.tensor([idx[l] for l in ytr_raw])
    yva = torch.tensor([idx[l] for l in yva_raw])
    Xtr = [x.to(DEV) for x in Xtr]
    Xva = [x.to(DEV) for x in Xva]
    ytr, yva = ytr.to(DEV), yva.to(DEV)

    if kind == "concat":
        model = DeepFusion([x.shape[1] for x in Xtr], len(labels)).to(DEV)
    elif kind == "dyn":
        model = DynGate([x.shape[1] for x in Xtr], len(labels)).to(DEV)
    else:
        model = GatedHead([x.shape[1] for x in Xtr], len(labels)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        out = model(Xtr)
        logits = out[0]
        loss = lossf(logits, ytr)
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                out = model(Xva)
                pred = out[0].argmax(1)
                acc = (pred == yva).float().mean().item()
            best = max(best, acc)
    gate_w = None
    try:
        model.eval()
        with torch.no_grad():
            out = model(Xva)
        if kind == "dyn":
            gate_w = [round(float(v), 3) for v in out[2].mean(0).cpu()]
        else:
            gate_w = [round(float(x), 3) for x in torch.softmax(model.gate, 0).cpu()]
    except Exception:
        pass
    return best, gate_w


for el in ELS:
    r1, _ = train_eval(el, "concat")
    r2, g = train_eval(el, "gated")
    r3, gd = train_eval(el, "dyn")
    print("%-16s concat %.1f%%  gated %.1f%%  dyn %.1f%%  gate_fixed=%s  gate_dyn_mean=%s"
          % (el, r1 * 100, r2 * 100, r3 * 100, g, gd), flush=True)
