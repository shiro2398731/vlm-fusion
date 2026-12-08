# -*- coding: utf-8 -*-
"""检索式附录试点：融合向量做索引，检索相似训练样本，作为参考文本拼进提示词。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import requests

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
API = "http://127.0.0.1:8078/api/predict"
OUT = os.environ.get("RET_OUT", r"C:\vlm-fusion\docs\retrieval_appendix.json")
CAP = 800
TOP_K = int(os.environ.get("RET_TOPK", "5"))
VAL_CAP = int(os.environ.get("RET_CAP", "10"))
ELS = os.environ.get("RET_ELS", "coral_dhw").split(",")


def load(el, split, cap_n=CAP):
    p = os.path.join(LF, "train_%s_json%s.json" % (el, split))
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    cap, keep = {}, []
    for r in rows:
        lab = r.get("label")
        if cap.get(lab, 0) >= cap_n:
            continue
        cap[lab] = cap.get(lab, 0) + 1
        keep.append(r)
    return keep


def embed(el, rows):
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
        v = np.concatenate(vec)
        v = v / (np.linalg.norm(v) + 1e-8)
        out.append(v)
    return np.stack(out)


def predict(el, img, extra=""):
    with open(img, "rb") as f:
        data = {"element": el, "fusion": "0"}
        if extra:
            data["extra_text"] = extra
        r = requests.post(API, data=data, files={"file": ("x.png", f, "image/png")}, timeout=600)
    d = r.json()
    p = d.get("prediction", d)
    return p.get("severity")


def run(el):
    tr, va = load(el, ""), load(el, "_val", VAL_CAP)
    Xtr, Xva = embed(el, tr), embed(el, va)
    ytr = [r["label"] for r in tr]
    base_ok = app_ok = n = 0
    details = []
    for i, r in enumerate(va):
        img = r.get("image") or r["images"][0]
        sims = Xtr @ Xva[i]
        idx = np.argsort(-sims)[:TOP_K]
        refs = [(ytr[j], float(sims[j])) for j in idx]
        app = "Reference cases retrieved from the training set by feature similarity: " + "; ".join(
            "%s (%.2f)" % (lab, s) for lab, s in refs) + ". Use them only as supporting reference; the image and measurements decide."
        truth = r["label"]
        try:
            s0 = predict(el, img, "")
            s1 = predict(el, img, app)
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:120], flush=True)
            continue
        n += 1
        base_ok += (s0 == truth)
        app_ok += (s1 == truth)
        details.append({"truth": truth, "base": s0, "appendix": s1,
                        "refs": [{"label": l, "sim": round(s, 3)} for l, s in refs]})
    print("%-14s n=%d base %d/%d appendix %d/%d" % (el, n, base_ok, n, app_ok, n), flush=True)
    return {"element": el, "n": n, "base_ok": base_ok, "appendix_ok": app_ok, "details": details}


if __name__ == "__main__":
    out = []
    for el in ELS:
        try:
            out.append(run(el))
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT, flush=True)
