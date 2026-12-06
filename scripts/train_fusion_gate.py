# -*- coding: utf-8 -*-
"""带物理特征 + 自适应门控的深度融合网络训练（可断点续跑）。

用法:
  python scripts/train_fusion_gate.py            # 全部已训练元素
  python scripts/train_fusion_gate.py <element>  # 单个元素
环境变量: CAP(默认800) EPOCHS(60) GATE(dynamic) FORCE(1 重训已有)
"""
import glob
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
OUT = os.environ.get("VLM_GATE_OUT", r"C:\vlm-fusion\outputs\fusion_nets_gate")
DOCS = os.environ.get("VLM_GATE_DOCS", r"C:\vlm-fusion\docs")
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAP = int(os.environ.get("CAP", "800"))
EPOCHS = int(os.environ.get("EPOCHS", "60"))
GATE = os.environ.get("GATE", "dynamic")
FORCE = os.environ.get("FORCE", "0") == "1"
FIELDS = ["mean_mm", "max_mm", "anom_median", "hs_max", "area_frac", "mean_fsc", "median_mm"]


def rows_of(el, split):
    p = os.path.join(VAL, "train_%s_json%s.json" % (el, split))
    if not os.path.exists(p):
        return []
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


def encoders(el):
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in ex.values():
        e.load()
    return ex


def deep(ex, el, rows):
    xs = [[], [], []]
    for r in rows:
        img = r.get("image") or r["images"][0]
        for i, (name, e) in enumerate(ex.items()):
            b = e.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
    return [torch.stack(x) for x in xs]


def phys(rows, mu=None, sd=None):
    raw = []
    for r in rows:
        vals = []
        for f in FIELDS:
            try:
                vals.append(float(r.get(f)))
            except (TypeError, ValueError):
                vals.append(np.nan)
        raw.append(vals)
    arr = np.asarray(raw, dtype=np.float32)
    if mu is None:
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = np.where(np.isfinite((arr - mu) / sd), (arr - mu) / sd, 0.0)
    has = (~np.isnan(arr)).any(axis=1).astype(np.float32).reshape(-1, 1)
    return torch.tensor(np.concatenate([z, has], axis=1), dtype=torch.float32), mu, sd


def train_one(el, els=None):
    net_p = os.path.join(OUT, el + "_deep.pt")
    if os.path.exists(net_p) and not FORCE:
        print("skip", el, flush=True)
        return
    tr, va = rows_of(el, ""), rows_of(el, "_val")
    if not tr or not va:
        print("no data", el, flush=True)
        return
    ex = encoders(el)
    Xtr, Xva = deep(ex, el, tr), deep(ex, el, va)
    ptr, mu, sd = phys(tr)
    pva, _, _ = phys(va, mu, sd)
    ytr_raw = [r.get("label") for r in tr]
    yva_raw = [r.get("label") for r in va]
    labels = sorted(set(ytr_raw) | set(yva_raw))
    idx = {l: i for i, l in enumerate(labels)}
    ytr = torch.tensor([idx[l] for l in ytr_raw]).to(DEV)
    yva = torch.tensor([idx[l] for l in yva_raw]).to(DEV)
    Xtr = [x.to(DEV) for x in Xtr]
    Xva = [x.to(DEV) for x in Xva]
    ptr, pva = ptr.to(DEV), pva.to(DEV)

    model = DeepFusion([x.shape[1] for x in Xtr], len(labels),
                       phys_dim=len(FIELDS), gate_mode=GATE).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best, best_state = 0.0, None
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        logits, _ = model(Xtr, ptr)
        loss = lossf(logits, ytr)
        if GATE == "dynamic":
            w = model.gate_weights(Xtr, ptr)
            ent = -(w * torch.log(w + 1e-8)).sum(1).mean()
            loss = loss - 0.02 * ent + 0.1 * w.mean(0).var()
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                logits, _ = model(Xva, pva)
                acc = (logits.argmax(1) == yva).float().mean().item()
            if acc >= best:
                best = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    paths = {k: os.path.join(PROBES, "%s_%s_probe.joblib" % (el, k if k != "dino" else "dinov2"))
             for k in ("clip", "resnet", "dino")}
    torch.save({"state": best_state, "labels": labels,
                "dims": [x.shape[1] for x in Xtr], "paths": paths,
                "hidden": 256, "gate_mode": GATE,
                "phys_dim": len(FIELDS), "phys_fields": FIELDS,
                "phys_mu": mu.tolist(), "phys_sd": sd.tolist()}, net_p)
    doc = {"element": el, "val_acc": round(best * 100, 2), "gate_mode": GATE,
           "phys_dim": len(FIELDS), "n_train": len(tr), "n_val": len(va)}
    json.dump(doc, open(os.path.join(DOCS, "gate_%s.json" % el), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("%-18s gate=%s val %.1f%% (train %d)" % (el, GATE, best * 100, len(tr)), flush=True)
    del ex, Xtr, Xva
    torch.cuda.empty_cache()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        els = [sys.argv[1]]
    else:
        els = sorted(os.path.basename(p)[:-len("_clip_probe.joblib")]
                     for p in glob.glob(os.path.join(PROBES, "*_clip_probe.joblib")))
    for el in els:
        try:
            train_one(el)
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:200], flush=True)
