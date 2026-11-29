# -*- coding: utf-8 -*-
"""特征层堆叠：三路探针分数 → 逻辑回归，coral 训练/验证。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
OUT = r"C:\vlm-fusion\docs\stacking_coral.json"
EL = "coral_dhw"

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor

encs = {
    "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, EL + "_clip_probe.joblib")),
    "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, EL + "_dinov2_probe.joblib")),
    "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, EL + "_resnet_probe.joblib")),
}
for e in encs.values():
    e.load()

def feats(img):
    out = []
    for name, ex in encs.items():
        b = ex.extract(FeatureBundle(element=EL, image_path=img), labels=ex.labels_probe)
        sc = b.semantic_scores if name == "clip" else b.visual_scores
        out.extend([float(sc.get(str(l), 0.0)) for l in ex.labels_probe])
    return out

def load(split):
    rows = json.load(open(os.path.join(VAL_DIR, "train_%s_json%s.json" % (EL, split)), encoding="utf-8"))
    rows = [r for r in rows if os.path.exists(r.get("image", ""))]
    X, y = [], []
    for r in rows:
        X.append(feats(r["image"]))
        y.append(r.get("label"))
    return np.array(X), y

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

Xtr, ytr = load("")
Xva, yva = load("_val")
print("train", Xtr.shape, "val", Xva.shape, flush=True)

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
clf.fit(Xtr, ytr)
pred = clf.predict(Xva)
acc = float((pred == np.array(yva)).mean())
print("stacking val sev acc %.1f%% (%d/%d)" % (100 * acc, int((pred == np.array(yva)).sum()), len(yva)), flush=True)

dec = None
p = os.path.join(r"C:\vlm-fusion\outputs\four_groups", "%s_decision_semantic.json" % EL)
if os.path.exists(p):
    dec = json.load(open(p, encoding="utf-8"))
res = {"element": EL, "train_n": len(ytr), "val_n": len(yva),
       "stacking_acc": round(100 * acc, 2),
       "stacking_ok": int((pred == np.array(yva)).sum()),
       "decision_file": dec}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", OUT)
