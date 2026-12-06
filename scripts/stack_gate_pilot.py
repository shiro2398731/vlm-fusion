# -*- coding: utf-8 -*-
"""stack 元素能否也接门控：三路探针分数 + 物理特征，门控 vs 逻辑回归。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor
from fusion.net import DeepFusion

VAL = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAP = 400
EPOCHS = 60
SKIP = ("label", "stamp", "date", "datetime", "image", "images", "lat", "lon", "id", "split")
ELS = sys.argv[1:] or ["coral_dhw", "hurricane_rain", "wind_gale"]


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


def fields_of(rows):
    counts = {}
    for r in rows:
        for k, v in r.items():
            if k in SKIP or not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            counts[k] = counts.get(k, 0) + 1
    out = []
    for k, c in counts.items():
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        if c >= 0.3 * len(rows) and len(vals) > 3 and float(np.std(vals)) > 1e-6:
            out.append(k)
    return out[:8]


def phys(rows, fields, mu=None, sd=None):
    if not fields:
        return np.zeros((len(rows), 1), np.float32), np.zeros(0, np.float32), np.ones(0, np.float32)
    arr = np.array([[float(r[f]) if isinstance(r.get(f), (int, float)) else np.nan for f in fields]
                    for r in rows], dtype=np.float32)
    if mu is None:
        mu = np.nanmean(arr, 0)
        sd = np.nanstd(arr, 0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = np.where(np.isfinite((arr - mu) / sd), (arr - mu) / sd, 0.0)
    has = (~np.isnan(arr)).any(1).astype(np.float32).reshape(-1, 1)
    return np.concatenate([z, has], 1).astype(np.float32), mu, sd


def probe_feats(el, rows):
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
    }
    for e in ex.values():
        e.load()
    blocks = [[], [], []]
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, (name, e) in enumerate(ex.items()):
            b = e.extract(FeatureBundle(element=el, image_path=img), labels=e.labels_probe)
            sc = b.semantic_scores if name == "clip" else b.visual_scores
            blocks[i].append([float(sc.get(str(l), 0.0)) for l in e.labels_probe])
    return [np.asarray(b, np.float32) for b in blocks]


def run(el):
    tr, va = load_rows(el, ""), load_rows(el, "_val")
    fields = fields_of(tr)
    Btr, Bva = probe_feats(el, tr), probe_feats(el, va)
    ptr, mu, sd = phys(tr, fields)
    pva, _, _ = phys(va, fields, mu, sd)
    labels = sorted({r["label"] for r in tr} | {r["label"] for r in va})
    idx = {l: i for i, l in enumerate(labels)}
    ytr = np.array([idx[r["label"]] for r in tr])
    yva = np.array([idx[r["label"]] for r in va])

    Xtr = np.concatenate(Btr, 1)
    Xva = np.concatenate(Bva, 1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    acc_lr = float((lr.predict(Xva) == yva).mean() * 100)

    Xtr_t = [torch.tensor(b) for b in Btr]
    Xva_t = [torch.tensor(b) for b in Bva]
    net = DeepFusion([b.shape[1] for b in Btr], len(labels), hidden=64,
                     phys_dim=len(fields), gate_mode="dynamic").to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    ytr_t = torch.tensor(ytr).to(DEV)
    yva_t = torch.tensor(yva).to(DEV)
    ptr_t, pva_t = torch.tensor(ptr).to(DEV), torch.tensor(pva).to(DEV)
    best = 0.0
    for ep in range(EPOCHS):
        net.train()
        opt.zero_grad()
        logits, _ = net([x.to(DEV) for x in Xtr_t], ptr_t if fields else None)
        loss = lossf(logits, ytr_t)
        if fields:
            w = net.gate_weights([x.to(DEV) for x in Xtr_t], ptr_t)
            ent = -(w * torch.log(w + 1e-8)).sum(1).mean()
            loss = loss - 0.02 * ent + 0.1 * w.mean(0).var()
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == EPOCHS - 1:
            net.eval()
            with torch.no_grad():
                logits, _ = net([x.to(DEV) for x in Xva_t], pva_t if fields else None)
                best = max(best, float((logits.argmax(1) == yva_t).float().mean()) * 100)
    print("%-18s LR %.1f%%  gate %.1f%%  fields=%s" % (el, acc_lr, best, fields), flush=True)
    return {"element": el, "lr": round(acc_lr, 2), "gate": round(best, 2), "fields": fields}


if __name__ == "__main__":
    out = []
    for el in ELS:
        try:
            out.append(run(el))
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:200], flush=True)
    json.dump(out, open(r"C:\vlm-fusion\docs\stack_gate.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
