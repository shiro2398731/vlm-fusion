# -*- coding: utf-8 -*-
"""强度回归全元素版：三路嵌入 → MLP → 物理量百分位。

自动从记录里挑一个连续物理量字段（按优先级），训练集百分位标定，验证集评估。
"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn as nn
import yaml

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
OUT = r"C:\vlm-fusion\docs\intensity_all.json"

PRIORITY = [
    "max_mm", "mean_mm", "hs_max", "mean_fsc", "area_frac", "max_dhw", "mean_aod",
    "max_uvai", "snow_cm", "frac_above", "p90_chla", "mean_sla_percentile",
    "ice_frac_pct", "mean_swe_mm", "max_so2_du", "n_hot", "hotspots",
    "max_wind_ms", "xrsb_flux", "dmi_c", "sst_anomaly_c", "min_dst",
    "median_mm", "mean_sm_percentile", "frac_cold", "water_frac", "dark_frac",
    "day_p90", "mean_ndvi_anomaly_pct", "sigma_mm",
]
ABS_FIELDS = {"dmi_c", "min_dst", "median_mm", "sigma_mm", "sst_anomaly_c"}


def pick_field(rows):
    keys = set()
    for r in rows[:20]:
        keys |= {k for k, v in r.items() if isinstance(v, (int, float))}
    for f in PRIORITY:
        if f in keys:
            return f
    return None


def load(el, split=""):
    p = os.path.join(VAL_DIR, "train_%s_json%s.json" % (el, split))
    if not os.path.exists(p):
        return []
    return [r for r in json.load(open(p, encoding="utf-8"))
            if (r.get("image") or (r.get("images") or [""])[0])]


def rank_pct(values, ref):
    ref = np.sort(np.asarray(ref, dtype=float))
    return np.searchsorted(ref, values) / max(1, len(ref)) * 100.0


def main():
    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)

    cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
    els = [k for k, v in cfg.items() if isinstance(v, dict) and v.get("enabled")]
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}

    for el in els:
        if el in res:
            continue
        net_p = os.path.join(NET_DIR, el + "_deep.pt")
        if not os.path.exists(net_p):
            continue
        tr, va = load(el, ""), load(el, "_val")
        field = pick_field(tr) if tr else None
        if not field:
            print(el, "no numeric field", flush=True)
            continue
        tr = [r for r in tr if isinstance(r.get(field), (int, float))]
        va = [r for r in va if isinstance(r.get(field), (int, float))]
        if len(tr) < 30 or not va:
            print(el, "skip n", len(tr), len(va), flush=True)
            continue

        ck = torch.load(net_p, map_location="cpu")
        encs = {}
        for name, path in (ck.get("paths") or {}).items():
            if not path:
                continue
            if name == "clip":
                ex = ClipProbeExtractor(probe_path=path)
            elif name == "resnet":
                ex = ResNetProbeExtractor(probe_path=path)
            else:
                ex = DinoProbeExtractor(probe_path=path)
            ex.load(); encs[name] = ex

        def feats(rows):
            X = []
            for r in rows:
                img = r.get("image") or r["images"][0]
                xs = []
                for name, ex in encs.items():
                    b = ex.extract(FeatureBundle(element=el, image_path=img))
                    v = b.semantic_vector if name == "clip" else b.visual_vector
                    xs.append(np.asarray(v, dtype=np.float32))
                X.append(np.concatenate(xs))
            return np.asarray(X, dtype=np.float32)

        def vals(rows):
            v = np.asarray([r[field] for r in rows], dtype=float)
            return np.abs(v) if field in ABS_FIELDS else v

        Xtr, Xva = feats(tr), feats(va)
        ytr = rank_pct(vals(tr), vals(tr))
        yva = rank_pct(vals(va), vals(tr))

        net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(256, 1)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        xt = torch.tensor(Xtr).cuda()
        yt = torch.tensor(ytr, dtype=torch.float32).cuda().unsqueeze(1)
        for ep in range(200):
            net.train(); opt.zero_grad()
            nn.functional.mse_loss(net(xt), yt / 100.0).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(torch.tensor(Xva).cuda()).squeeze(1).cpu().numpy() * 100.0
        mae = float(np.mean(np.abs(pv - yva)))
        rho = float(np.corrcoef(np.argsort(np.argsort(pv)),
                                np.argsort(np.argsort(yva)))[0, 1]) if len(yva) > 2 else 0.0
        res[el] = {"field": field, "n_train": len(tr), "n_val": len(va),
                   "mae": round(mae, 2), "spearman": round(rho, 3)}
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("%-20s %-22s mae %5.1f rho %5.2f (tr %d va %d)" % (
            el, field, mae, rho, len(tr), len(va)), flush=True)

    print("saved", OUT, "elements", len(res))


if __name__ == "__main__":
    main()
