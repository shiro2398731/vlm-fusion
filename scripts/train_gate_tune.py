# -*- coding: utf-8 -*-
"""回退元素门控调优：自动发现物理字段 + 温度/正则网格，按验证集选最优。

用法: python scripts/train_gate_tune.py [element ...]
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
CACHE = r"C:\vlm-fusion\outputs\gate_cache_tuned"
OUT = r"C:\vlm-fusion\outputs\fusion_nets_gate_tuned"
DOCS = r"C:\vlm-fusion\docs"
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CAP = int(os.environ.get("CAP", "800"))
EPOCHS = int(os.environ.get("EPOCHS", "60"))
SKIP = ("label", "stamp", "date", "datetime", "image", "images", "lat", "lon", "id", "split")
DEFAULT_ELS = ["hurricane_opt", "coastal_sla", "volcano_so2", "geomagnetic",
               "flood_precip_global", "uvai_dust"]
GRID = [(1.0, 0.02, 0.1), (2.0, 0.05, 0.1), (1.0, 0.05, 0.2), (2.0, 0.1, 0.2)]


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


def discover_fields(rows, max_fields=10):
    counts = {}
    for r in rows:
        for k, v in r.items():
            if k in SKIP or not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            counts[k] = counts.get(k, 0) + 1
    cand = [k for k, c in counts.items() if c >= 0.3 * len(rows)]
    out = []
    for k in cand:
        vals = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        if len(vals) >= 3 and float(np.std(vals)) > 1e-6:
            out.append(k)
    return out[:max_fields]


def phys(rows, fields, mu=None, sd=None):
    if not fields:
        return torch.zeros(len(rows), 1), np.zeros(0, np.float32), np.ones(0, np.float32)
    raw = []
    for r in rows:
        raw.append([float(r[f]) if isinstance(r.get(f), (int, float)) else np.nan for f in fields])
    arr = np.asarray(raw, dtype=np.float32)
    if mu is None:
        mu = np.nanmean(arr, axis=0)
        sd = np.nanstd(arr, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = np.where(np.isfinite((arr - mu) / sd), (arr - mu) / sd, 0.0)
    has = (~np.isnan(arr)).any(axis=1).astype(np.float32).reshape(-1, 1)
    return torch.tensor(np.concatenate([z, has], axis=1), dtype=torch.float32), mu, sd


def load_features(el, tr, va):
    cache = os.path.join(CACHE, "%s_cap%d.pt" % (el, CAP))
    if os.path.exists(cache):
        d = torch.load(cache, map_location="cpu")
        return d["Xtr"], d["Xva"], d["ytr"], d["yva"]
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in ex.values():
        e.load()

    def embed(rows):
        xs = [[], [], []]
        for r in rows:
            img = r.get("image") or r["images"][0]
            for i, (name, e) in enumerate(ex.items()):
                b = e.extract(FeatureBundle(element=el, image_path=img))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                xs[i].append(torch.tensor(np.asarray(v, dtype=np.float32)))
        return [torch.stack(x) for x in xs]

    Xtr, Xva = embed(tr), embed(va)
    ytr = [r.get("label") for r in tr]
    yva = [r.get("label") for r in va]
    torch.save({"Xtr": Xtr, "Xva": Xva, "ytr": ytr, "yva": yva}, cache)
    return Xtr, Xva, ytr, yva


def train_one(el, temp, lam_ent, lam_bal, Xtr, Xva, ytr_raw, yva_raw, ptr, pva, fields):
    labels = sorted(set(ytr_raw) | set(yva_raw))
    idx = {l: i for i, l in enumerate(labels)}
    ytr = torch.tensor([idx[l] for l in ytr_raw]).to(DEV)
    yva = torch.tensor([idx[l] for l in yva_raw]).to(DEV)
    Xtr = [x.to(DEV) for x in Xtr]
    Xva = [x.to(DEV) for x in Xva]
    ptr, pva = ptr.to(DEV), pva.to(DEV)
    phys_dim = 0 if not fields else len(fields)
    model = DeepFusion([x.shape[1] for x in Xtr], len(labels),
                       phys_dim=phys_dim, gate_mode="dynamic", gate_temp=temp).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    best, best_state = 0.0, None
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        logits, _ = model(Xtr, ptr if phys_dim else None)
        loss = lossf(logits, ytr)
        if phys_dim:
            w = model.gate_weights(Xtr, ptr)
            ent = -(w * torch.log(w + 1e-8)).sum(1).mean()
            loss = loss - lam_ent * ent + lam_bal * w.mean(0).var()
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                logits, _ = model(Xva, pva if phys_dim else None)
                acc = (logits.argmax(1) == yva).float().mean().item()
            if acc >= best:
                best = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best, best_state, labels


def run_el(el):
    net_p = os.path.join(OUT, el + "_deep.pt")
    if os.path.exists(net_p):
        print("skip", el, flush=True)
        return
    tr, va = rows_of(el, ""), rows_of(el, "_val")
    if not tr or not va:
        print("no data", el, flush=True)
        return
    fields = discover_fields(tr)
    Xtr, Xva, ytr_raw, yva_raw = load_features(el, tr, va)
    ptr, mu, sd = phys(tr, fields)
    pva, _, _ = phys(va, fields, mu, sd)
    best = (0.0, None, None, None)
    for temp, le, lb in GRID:
        acc, state, labels = train_one(el, temp, le, lb, Xtr, Xva, ytr_raw, yva_raw, ptr, pva, fields)
        print("  %s temp=%.1f ent=%.2f bal=%.2f -> %.1f%%" % (el, temp, le, lb, acc * 100), flush=True)
        if acc > best[0]:
            best = (acc, state, labels, (temp, le, lb))
    acc, state, labels, hp = best
    if state is None:
        print("FAIL", el, flush=True)
        return
    paths = {k: os.path.join(PROBES, "%s_%s_probe.joblib" % (el, k if k != "dino" else "dinov2"))
             for k in ("clip", "resnet", "dino")}
    torch.save({"state": state, "labels": labels, "dims": [x.shape[1] for x in Xtr],
                "paths": paths, "hidden": 256, "gate_mode": "dynamic",
                "gate_temp": hp[0], "lam_ent": hp[1], "lam_bal": hp[2],
                "phys_dim": len(fields), "phys_fields": fields,
                "phys_mu": mu.tolist(), "phys_sd": sd.tolist()}, net_p)
    json.dump({"element": el, "val_acc": round(acc * 100, 2), "gate_temp": hp[0],
               "lam_ent": hp[1], "lam_bal": hp[2], "phys_fields": fields,
               "n_train": len(tr), "n_val": len(va)},
              open(os.path.join(DOCS, "gate_tuned_%s.json" % el), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("%-18s BEST %.1f%% fields=%s temp=%.1f" % (el, acc * 100, fields, hp[0]), flush=True)


if __name__ == "__main__":
    els = sys.argv[1:] or DEFAULT_ELS
    for el in els:
        try:
            run_el(el)
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:200], flush=True)
