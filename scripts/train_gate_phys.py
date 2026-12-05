# -*- coding: utf-8 -*-
"""物理特征 + 门控对照：none / static / dynamic。

物理向量 = 7 个数值字段（逐元素 z-score）+ 1 位“是否有物理量”掩码。
dynamic 模式加熵正则，抑制门控塌缩到单路。
"""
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
EPOCHS = 60
FIELDS = ["mean_mm", "max_mm", "anom_median", "hs_max", "area_frac", "mean_fsc", "median_mm"]
ELS = ["gpm_nt", "wave", "snow_fsc", "marine_heatwave", "coral_dhw"]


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


def deep_features(el, rows):
    encs = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in encs.values():
        e.load()
    xs = [[], [], []]
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, (name, ex) in enumerate(encs.items()):
            b = ex.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
    return [torch.stack(x) for x in xs]


def phys_matrix(el, rows, mu=None, sd=None):
    raw = []
    for r in rows:
        vals = []
        for f in FIELDS:
            v = r.get(f)
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                vals.append(np.nan)
        raw.append(vals)
    arr = np.asarray(raw, dtype=np.float32)
    if mu is None:
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = (arr - mu) / sd
    z = np.where(np.isfinite(z), z, 0.0)
    has = (~np.isnan(arr)).any(axis=1).astype(np.float32).reshape(-1, 1)
    return torch.tensor(np.concatenate([z, has], axis=1), dtype=torch.float32), mu, sd


def run(el, mode):
    cache = os.path.join(CACHE, el + ".pt")
    d = torch.load(cache, map_location="cpu") if os.path.exists(cache) else None
    if d is not None and "ptr" in d:
        Xtr, Xva, ytr_raw, yva_raw, ptr, pva = (d["Xtr"], d["Xva"], d["ytr"], d["yva"],
                                               d["ptr"], d["pva"])
    else:
        tr, va = load_rows(el, ""), load_rows(el, "_val")
        Xtr, Xva = deep_features(el, tr), deep_features(el, va)
        ptr, mu, sd = phys_matrix(el, tr)
        pva, _, _ = phys_matrix(el, va, mu, sd)
        ytr_raw = [r.get("label") for r in tr]
        yva_raw = [r.get("label") for r in va]
        torch.save({"Xtr": Xtr, "Xva": Xva, "ytr": ytr_raw, "yva": yva_raw,
                    "ptr": ptr, "pva": pva}, cache)
    labels = sorted(set(ytr_raw) | set(yva_raw))
    idx = {l: i for i, l in enumerate(labels)}
    ytr = torch.tensor([idx[l] for l in ytr_raw]).to(DEV)
    yva = torch.tensor([idx[l] for l in yva_raw]).to(DEV)
    Xtr = [x.to(DEV) for x in Xtr]
    Xva = [x.to(DEV) for x in Xva]
    ptr, pva = ptr.to(DEV), pva.to(DEV)

    phys_dim = 0 if mode == "none" else ptr.shape[1] - 1
    model = DeepFusion([x.shape[1] for x in Xtr], len(labels),
                       phys_dim=phys_dim, gate_mode=mode).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        logits, _ = model(Xtr, ptr if phys_dim else None)
        loss = lossf(logits, ytr)
        if mode == "dynamic":
            w = model.gate_weights(Xtr, ptr)
            ent = -(w * torch.log(w + 1e-8)).sum(1).mean()
            balance = w.mean(0).var()
            loss = loss - 0.02 * ent + 0.1 * balance
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                logits, _ = model(Xva, pva if phys_dim else None)
                acc = (logits.argmax(1) == yva).float().mean().item()
            best = max(best, acc)
    gw = None
    with torch.no_grad():
        if phys_dim:
            gw = [round(float(v), 3) for v in model.gate_weights(Xva, pva).mean(0).cpu()]
    return best, gw


for el in ELS:
    r0, _ = run(el, "none")
    r1, g1 = run(el, "static")
    r2, g2 = run(el, "dynamic")
    print("%-16s none %.1f  static %.1f  dynamic %.1f  gate_dyn=%s"
          % (el, r0 * 100, r1 * 100, r2 * 100, g2), flush=True)
