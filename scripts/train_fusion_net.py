# -*- coding: utf-8 -*-
"""逐元素训练深度融合网络：三路嵌入 → DeepFusion，保存 pt + val 准确率。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn as nn

from fusion.net import DeepFusion
from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, ResNetProbeExtractor, DinoProbeExtractor

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
OUT_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
DOCS = r"C:\vlm-fusion\docs"
PROBES = r"C:\vlm-fusion\outputs\probes"
EL = sys.argv[1]
MAX_PER_CLASS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
EPOCHS = int(os.environ.get("EPOCHS", "30"))
HIDDEN = int(os.environ.get("HIDDEN", "256"))
DROPOUT = float(os.environ.get("DROPOUT", "0.2"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)


def load_rows(split):
    p = os.path.join(VAL_DIR, "train_%s_json%s.json" % (EL, split))
    rows = json.load(open(p, encoding="utf-8"))
    rows = [r for r in rows
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    cap = {}
    keep = []
    for r in rows:
        lab = r.get("label")
        if cap.get(lab, 0) >= MAX_PER_CLASS:
            continue
        cap[lab] = cap.get(lab, 0) + 1
        keep.append(r)
    return keep


encs = {
    "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, EL + "_clip_probe.joblib")),
    "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, EL + "_resnet_probe.joblib")),
    "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, EL + "_dinov2_probe.joblib")),
}
for e in encs.values():
    e.load()


def embed(img):
    out = []
    for name, ex in encs.items():
        b = ex.extract(FeatureBundle(element=EL, image_path=img))
        v = b.semantic_vector if name == "clip" else b.visual_vector
        out.append(torch.tensor(np.asarray(v, dtype=np.float32), dtype=torch.float32))
    return out


def build(rows):
    xs = [[], [], []]
    ys = []
    for r in rows:
        img = r.get("image") or r["images"][0]
        vs = embed(img)
        for i, v in enumerate(vs):
            xs[i].append(v)
        ys.append(r.get("label"))
    return [torch.stack(x).to(DEV) for x in xs], ys


tr_rows = load_rows("")
va_rows = load_rows("_val")
Xtr, ytr_raw = build(tr_rows)
Xva, yva_raw = build(va_rows)
labels = sorted(set(ytr_raw) | set(yva_raw))
idx = {l: i for i, l in enumerate(labels)}
ytr = torch.tensor([idx[l] for l in ytr_raw], device=DEV)
yva = torch.tensor([idx[l] for l in yva_raw], device=DEV)
dims = [Xtr[0].shape[1], Xtr[1].shape[1], Xtr[2].shape[1]]
print("%s train %d val %d dims %s" % (EL, len(ytr), len(yva), dims), flush=True)

model = DeepFusion(dims, len(labels), hidden=HIDDEN, dropout=DROPOUT).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss()

for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(ytr), device=DEV)
    for i in range(0, len(perm), 64):
        bi = perm[i:i + 64]
        xs = [x[bi] for x in Xtr]
        opt.zero_grad()
        logits, _ = model(xs)
        loss = lossf(logits, ytr[bi])
        loss.backward()
        opt.step()

model.eval()
with torch.no_grad():
    logits, _ = model(Xva)
    pred = logits.argmax(-1)
    ok = int((pred == yva).sum())
    acc = 100.0 * ok / len(yva)
    w = torch.softmax(model.gate, 0).cpu().tolist()

torch.save({"state": model.state_dict(), "labels": labels, "dims": dims,
            "paths": {k: getattr(v, "probe_path", None) for k, v in encs.items()},
            "val_acc": round(acc, 2), "element": EL}, os.path.join(OUT_DIR, EL + "_deep.pt"))
res = {"element": EL, "train_n": len(ytr), "val_n": len(yva), "dims": dims,
       "val_acc": round(acc, 2), "val_ok": ok, "gate": [round(x, 3) for x in w]}
json.dump(res, open(os.path.join(DOCS, "deep_%s.json" % EL), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("%-20s deep val %d/%d (%.1f%%) gate %s" % (
    EL, ok, len(yva), acc, [round(x, 2) for x in w]), flush=True)
