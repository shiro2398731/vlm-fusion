# -*- coding: utf-8 -*-
"""通用特征层堆叠：三路探针分数 → 逻辑回归（逐元素）。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
CAP = r"C:\vlmdisaster\处理方案\元素能力_20261125.json"
OUTDIR = r"C:\vlm-fusion\docs"
STACK_DIR = r"C:\vlm-fusion\outputs\stackers"

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

EL = sys.argv[1]
MAX_PER_CLASS = int(sys.argv[2]) if len(sys.argv) > 2 else 400

def main():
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
        rows = keep
        X, y = [], []
        for r in rows:
            img = r.get("image") or r["images"][0]
            X.append(feats(img)); y.append(r.get("label"))
        return np.array(X), y

    Xtr, ytr = load("")
    Xva, yva = load("_val")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xva)
    ok = int((pred == np.array(yva)).sum())
    acc = round(100.0 * ok / len(yva), 2)
    dec = None
    pd_ = os.path.join(r"C:\vlm-fusion\outputs\four_groups", "%s_decision_semantic.json" % EL)
    if os.path.exists(pd_):
        dec = json.load(open(pd_, encoding="utf-8"))
    cap = json.load(open(CAP, encoding="utf-8")).get(EL, {})
    res = {"element": EL, "train_n": len(ytr), "val_n": len(yva),
           "stacking_acc": acc, "stacking_ok": ok,
           "baseline_sev": cap.get("sev"), "decision": dec}
    out = os.path.join(OUTDIR, "stacking_%s.json" % EL)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import joblib
    os.makedirs(STACK_DIR, exist_ok=True)
    joblib.dump({"model": clf, "labels": [str(x) for x in clf.classes_],
                 "paths": {"clip": encs["clip"].probe_path,
                           "dino": encs["dino"].probe_path,
                           "resnet": encs["resnet"].probe_path},
                 "val_acc": acc},
                os.path.join(STACK_DIR, EL + "_stack.joblib"))
    print("%-18s stacking %d/%d (%.1f%%)  baseline sev %s  decision %s" % (
        EL, ok, len(yva), acc, cap.get("sev"),
        (dec or {}).get("sev_ok", "-")), flush=True)

if __name__ == "__main__":
    main()
