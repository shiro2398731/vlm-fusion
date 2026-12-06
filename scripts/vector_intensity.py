# -*- coding: utf-8 -*-
"""融合向量的增量信息：用向量做强度回归，对比分数期望值。

若向量回归的 MAE / 秩相关优于分数期望值，说明向量携带分数之外的连续信息，
才值得考虑注入基座；否则注入只是重复信息。
"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor
from fusion.net import DeepFusion

VAL = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
GATE = r"C:\vlm-fusion\outputs\fusion_nets_gate"
ELS = ["gpm_nt", "wave", "coral_dhw", "hurricane_rain"]


def load(el, split, cap=400):
    p = os.path.join(VAL, "train_%s_json%s.json" % (el, split))
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    c, keep = {}, []
    for r in rows:
        lab = r.get("label")
        if c.get(lab, 0) >= cap:
            continue
        c[lab] = c.get(lab, 0) + 1
        keep.append(r)
    return keep


def features(el, rows):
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
            xs[i].append(np.asarray(v, dtype=np.float32))
    return [np.stack(x) for x in xs]


def run(el):
    ck = torch.load(os.path.join(GATE, el + "_deep.pt"), map_location="cpu")
    labels = [str(x) for x in ck["labels"]]
    net = DeepFusion(ck["dims"], len(labels), hidden=ck.get("hidden", 256),
                     phys_dim=int(ck.get("phys_dim", 0) or 0),
                     gate_mode=ck.get("gate_mode", "none"),
                     gate_temp=ck.get("gate_temp", 1.0))
    net.load_state_dict(ck["state"])
    net.eval()
    tr, va = load(el, ""), load(el, "_val")
    Xtr, Xva = features(el, tr), features(el, va)
    ytr = np.array([labels.index(r["label"]) for r in tr])
    yva = np.array([labels.index(r["label"]) for r in va])
    pd = int(ck.get("phys_dim", 0) or 0)
    ptr = torch.zeros(len(tr), pd + 1)
    pva = torch.zeros(len(va), pd + 1)
    with torch.no_grad():
        _, ftr = net([torch.tensor(x) for x in Xtr], ptr if pd else None)
        logits, fva = net([torch.tensor(x) for x in Xva], pva if pd else None)
        probs = torch.softmax(logits, 1).numpy()
    exp = (probs * np.arange(len(labels))).sum(1)
    reg = Ridge(alpha=1.0).fit(ftr.numpy(), ytr)
    pred = np.clip(reg.predict(fva.numpy()), 0, len(labels) - 1)
    mae_exp = float(np.abs(exp - yva).mean())
    mae_vec = float(np.abs(pred - yva).mean())
    rho_exp = spearmanr(exp, yva).correlation
    rho_vec = spearmanr(pred, yva).correlation
    print("%-16s n=%d classes=%d | 分数期望 MAE %.3f rho %.3f | 向量回归 MAE %.3f rho %.3f"
          % (el, len(va), len(labels), mae_exp, rho_exp, mae_vec, rho_vec), flush=True)
    return {"element": el, "n": len(va), "mae_exp": round(mae_exp, 4),
            "mae_vec": round(mae_vec, 4), "rho_exp": round(float(rho_exp), 4),
            "rho_vec": round(float(rho_vec), 4)}


if __name__ == "__main__":
    out = []
    for el in ELS:
        try:
            out.append(run(el))
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:200], flush=True)
    if out:
        json.dump(out, open(r"C:\vlm-fusion\docs\vector_intensity.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)

