# -*- coding: utf-8 -*-
"""对强度回归里不稳/弱相关的元素做修正：字段覆盖 + 特征标准化 + 3 种子平均。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn as nn

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
OUT = r"C:\vlm-fusion\docs\intensity_fixed.json"

# 元素 → 更合适的物理量字段
FIELD = {
    "gpm_nt": "mean_mm",
    "marine_heatwave": "area_frac",
    "earthquake_def": "median_mm",
    "green_tide": "frac_above",
    "iod": "dmi_c",
    "flare": "xrsb_flux",
    "hurricane_opt": "frac_cold",
}
ABS = {"median_mm", "dmi_c"}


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

    res = {}
    for el, field in FIELD.items():
        net_p = os.path.join(NET_DIR, el + "_deep.pt")
        if not os.path.exists(net_p):
            continue
        tr = [r for r in load(el) if isinstance(r.get(field), (int, float))]
        va = [r for r in load(el, "_val") if isinstance(r.get(field), (int, float))]
        if len(tr) < 30 or not va:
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
            return np.abs(v) if field in ABS else v

        Xtr, Xva = feats(tr), feats(va)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
        ytr = rank_pct(vals(tr), vals(tr))
        yva = rank_pct(vals(va), vals(tr))

        preds = []
        for seed in range(3):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                                nn.Linear(256, 1)).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-3)
            xt = torch.tensor(Xtr).cuda()
            yt = torch.tensor(ytr, dtype=torch.float32).cuda().unsqueeze(1) / 100.0
            for ep in range(300):
                net.train(); opt.zero_grad()
                nn.functional.mse_loss(net(xt), yt).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                preds.append(net(torch.tensor(Xva).cuda()).squeeze(1).cpu().numpy() * 100.0)
        pv = np.mean(preds, 0)
        mae = float(np.mean(np.abs(pv - yva)))
        rho = float(np.corrcoef(np.argsort(np.argsort(pv)),
                                np.argsort(np.argsort(yva)))[0, 1]) if len(yva) > 2 else 0.0
        res[el] = {"field": field, "n_train": len(tr), "n_val": len(va),
                   "mae": round(mae, 2), "spearman": round(rho, 3)}
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("%-18s %-18s mae %5.1f rho %5.2f" % (el, field, mae, rho), flush=True)
    print("saved", OUT)


if __name__ == "__main__":
    main()
