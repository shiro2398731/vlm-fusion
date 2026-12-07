# -*- coding: utf-8 -*-
"""用三路融合特征回归物理量：MAE / R² / Spearman。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
NETS = r"C:\vlm-fusion\outputs\fusion_nets_gate"
OUT = r"C:\vlm-fusion\docs\intensity_regression.json"
CAP = 800
ELS = [("gpm_nt", "mean_mm"), ("hurricane_rain", "max_mm"), ("wave", "hs_max"),
       ("snow_fsc", "mean_fsc"), ("marine_heatwave", "area_frac"),
       ("coastal_sla", "mean_sla_percentile"), ("volcano_so2", "max_so2_du"),
       ("geomagnetic", "min_dst"), ("sea_ice_amsr2", "ice_frac_pct"),
       ("wind_gale", "max_wind_ms"), ("haze", "mean_aod"), ("coral_dhw", "max_dhw")]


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
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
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
    return np.stack(out)


def run(el, field):
    tr, va = load(el, ""), load(el, "_val")
    Xtr, Xva = features(el, tr), features(el, va)
    ytr = np.array([float(r[field]) for r in tr], dtype=np.float32)
    yva = np.array([float(r[field]) for r in va], dtype=np.float32)
    sc = StandardScaler().fit(Xtr)
    reg = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
    pred = reg.predict(sc.transform(Xva))
    mae = float(mean_absolute_error(yva, pred))
    r2 = float(r2_score(yva, pred))
    rho = float(spearmanr(pred, yva).correlation)
    std = float(np.std(yva))
    print("%-18s %-22s n=%4d MAE=%.3f (std %.2f, %.0f%%) R2=%.3f rho=%.3f"
          % (el, field, len(yva), mae, std, 100 * mae / std, r2, rho), flush=True)
    return {"element": el, "field": field, "n": len(yva), "mae": round(mae, 4),
            "std": round(std, 4), "mae_pct_std": round(100 * mae / std, 1),
            "r2": round(r2, 4), "spearman": round(rho, 4)}


if __name__ == "__main__":
    out = []
    for el, f in ELS:
        try:
            out.append(run(el, f))
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT, len(out), flush=True)
