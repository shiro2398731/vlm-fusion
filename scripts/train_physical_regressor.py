# -*- coding: utf-8 -*-
"""训练物理量回归头（Ridge），供 pipeline 输出物理强度估计。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
OUT = r"C:\vlm-fusion\outputs\physical_regressors"
os.makedirs(OUT, exist_ok=True)
CAP = 800
ELS = [("coastal_sla", "mean_sla_percentile", "%"),
       ("geomagnetic", "min_dst", "nT"),
       ("marine_heatwave", "area_frac", "%"),
       ("wave", "hs_max", "m"),
       ("gpm_nt", "mean_mm", "mm"),
       ("volcano_so2", "max_so2_du", "DU")]


def load(el, split):
    p = os.path.join(LF, "train_%s_json%s.json" % (el, split))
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
    paths = {k: os.path.join(PROBES, "%s_%s_probe.joblib" % (el, "dinov2" if k == "dino" else k))
             for k in ("clip", "resnet", "dino")}
    ex = {
        "clip": ClipProbeExtractor(probe_path=paths["clip"]),
        "resnet": ResNetProbeExtractor(probe_path=paths["resnet"]),
        "dino": DinoProbeExtractor(probe_path=paths["dino"]),
    }
    for e in ex.values():
        e.load()
    out = []
    for r in rows:
        img = r.get("image") or r["images"][0]
        vec = []
        for name, e in ex.items():
            b = e.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            vec.append(np.asarray(v, dtype=np.float32))
        out.append(np.concatenate(vec))
    return np.stack(out), paths


def run(el, field, unit):
    tr, va = load(el, ""), load(el, "_val")
    Xtr, paths = features(el, tr)
    Xva, _ = features(el, va)
    ytr = np.array([float(r[field]) for r in tr], dtype=np.float32)
    yva = np.array([float(r[field]) for r in va], dtype=np.float32)
    sc = StandardScaler().fit(Xtr)
    reg = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
    pred = reg.predict(sc.transform(Xva))
    mae = float(mean_absolute_error(yva, pred))
    r2 = float(r2_score(yva, pred))
    rho = float(spearmanr(pred, yva).correlation)
    p = os.path.join(OUT, el + "_ridge.joblib")
    joblib.dump({"scaler": sc, "model": reg, "field": field, "unit": unit,
                 "paths": paths, "n_train": len(tr), "n_val": len(va),
                 "mae": round(mae, 4), "r2": round(r2, 4), "spearman": round(rho, 4)},
                p)
    print("%-16s %-22s MAE=%.3f R2=%.3f rho=%.3f -> %s"
          % (el, field, mae, r2, rho, p), flush=True)


if __name__ == "__main__":
    for el, f, u in ELS:
        try:
            run(el, f, u)
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
