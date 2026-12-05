# -*- coding: utf-8 -*-
"""强度回归试点：三路嵌入 → MLP → 物理量百分位（0-100）。

用每个元素的物理量字段在训练集里做百分位标定，验证预测与真实百分位的相关/误差。
"""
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
OUT = r"C:\vlm-fusion\docs\intensity_pilot.json"

# 元素 → 主物理量字段（试点）
METRIC = {
    "gpm_nt": "mean_mm",
    "wave": "hs_max",
    "snow_fsc": "mean_fsc",
    "marine_heatwave": "area_frac",
    "coral_dhw": "max_dhw",
    "haze": "mean_aod",
    "uvai_dust": "max_uvai",
    "snowstorm": "snow_cm",
}


def load(el, split=""):
    p = os.path.join(VAL_DIR, "train_%s_json%s.json" % (el, split))
    if not os.path.exists(p):
        return []
    return [r for r in json.load(open(p, encoding="utf-8"))
            if (r.get("image") or (r.get("images") or [""])[0])
            and isinstance(r.get(METRIC[el]), (int, float))]


def rank_pct(values, ref):
    ref = np.sort(np.asarray(ref, dtype=float))
    return np.searchsorted(ref, values) / max(1, len(ref)) * 100.0


def main():
    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)

    res = {}
    for el, field in METRIC.items():
        net_p = os.path.join(NET_DIR, el + "_deep.pt")
        if not os.path.exists(net_p):
            continue
        tr = load(el, "")
        va = load(el, "_val")
        if len(tr) < 30 or not va:
            print(el, "skip", len(tr), len(va))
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
            for i, r in enumerate(rows):
                img = r.get("image") or r["images"][0]
                xs = []
                for name, ex in encs.items():
                    b = ex.extract(FeatureBundle(element=el, image_path=img))
                    v = b.semantic_vector if name == "clip" else b.visual_vector
                    xs.append(np.asarray(v, dtype=np.float32))
                X.append(np.concatenate(xs))
                if i % 50 == 0:
                    print(el, "feat", i, "/", len(rows), flush=True)
            return np.asarray(X, dtype=np.float32)

        Xtr, Xva = feats(tr), feats(va)
        ytr = rank_pct([r[field] for r in tr], [r[field] for r in tr])
        yva = rank_pct([r[field] for r in va], [r[field] for r in tr])

        net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(256, 1)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        xt = torch.tensor(Xtr).cuda(); yt = torch.tensor(ytr, dtype=torch.float32).cuda().unsqueeze(1)
        for ep in range(200):
            net.train(); opt.zero_grad()
            loss = nn.functional.mse_loss(net(xt), yt / 100.0)
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(torch.tensor(Xva).cuda()).squeeze(1).cpu().numpy() * 100.0
        mae = float(np.mean(np.abs(pv - yva)))
        if len(yva) > 2:
            rho = float(np.corrcoef(np.argsort(np.argsort(pv)), np.argsort(np.argsort(yva)))[0, 1])
        else:
            rho = 0.0
        res[el] = {"n_train": len(tr), "n_val": len(va), "mae": round(mae, 2),
                   "spearman": round(rho, 3), "field": field}
        print("%-18s mae %.1f rho %.2f (train %d val %d)" % (el, mae, rho, len(tr), len(va)), flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
