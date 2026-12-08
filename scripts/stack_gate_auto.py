# -*- coding: utf-8 -*-
"""剩余 stack 元素门控择优：门控 vs 逻辑回归，只保存更好的。"""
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

from fusion.net import DeepFusion
from scripts.stack_gate_pilot import fields_of, load_rows, phys, probe_feats

PROBES = r"C:\vlm-fusion\outputs\probes"
OUT = r"C:\vlm-fusion\outputs\stackers_gate"
DOCS = r"C:\vlm-fusion\docs"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 60
MARGIN = 0.5  # 门控至少高 0.5 个点才采用

ELS = ["coastal_nt", "coral_dhw", "drought_ndvi_clim", "groundwater_grace", "haze",
       "hurricane_rain", "sea_ice_amsr2", "snow_fsc", "waterlogging_pct",
       "volcano_thermal", "wildfire_smoke"]


def run(el):
    tr, va = load_rows(el, ""), load_rows(el, "_val")
    fields = fields_of(tr)
    Btr, Bva = probe_feats(el, tr), probe_feats(el, va)
    ptr, mu, sd = phys(tr, fields)
    pva, _, _ = phys(va, fields, mu, sd)
    labels = sorted({r["label"] for r in tr} | {r["label"] for r in va})
    ytr = np.array([labels.index(r["label"]) for r in tr])
    yva = np.array([labels.index(r["label"]) for r in va])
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
    best, best_state = 0.0, None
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
                acc = float((logits.argmax(1) == yva_t).float().mean()) * 100
            if acc >= best:
                best = acc
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    adopted = best >= acc_lr + MARGIN
    print("%-20s LR %.1f  gate %.1f  fields=%s  %s"
          % (el, acc_lr, best, fields, "ADOPT" if adopted else "keep-LR"), flush=True)
    rec = {"element": el, "lr": round(acc_lr, 2), "gate": round(best, 2),
           "fields": fields, "adopted": adopted}
    if adopted:
        paths = {"clip": os.path.join(PROBES, el + "_clip_probe.joblib"),
                 "dino": os.path.join(PROBES, el + "_dinov2_probe.joblib"),
                 "resnet": os.path.join(PROBES, el + "_resnet_probe.joblib")}
        torch.save({"state": best_state, "labels": labels, "dims": [b.shape[1] for b in Btr],
                    "paths": paths, "block_order": ["clip", "dino", "resnet"],
                    "hidden": 64, "gate_mode": "dynamic", "gate_temp": 1.0,
                    "phys_dim": len(fields), "phys_fields": fields,
                    "phys_mu": mu.tolist(), "phys_sd": sd.tolist(),
                    "val_acc": round(best, 2)}, os.path.join(OUT, el + "_gate.pt"))
    return rec


if __name__ == "__main__":
    out = []
    for el in ELS:
        try:
            out.append(run(el))
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
    json.dump(out, open(os.path.join(DOCS, "stack_gate_auto.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved", len(out), flush=True)
