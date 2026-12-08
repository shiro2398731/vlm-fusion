# -*- coding: utf-8 -*-
"""构建检索式附录索引：训练集三路嵌入 + 标签。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, DinoProbeExtractor, ResNetProbeExtractor

LF = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
OUT = r"C:\vlm-fusion\outputs\retrieval_index"
os.makedirs(OUT, exist_ok=True)
CAP = 800
ELS = ["gpm_nt", "wave", "coral_dhw"]


def run(el):
    p = os.path.join(LF, "train_%s_json.json" % el)
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    cap, keep = {}, []
    for r in rows:
        lab = r.get("label")
        if cap.get(lab, 0) >= CAP:
            continue
        cap[lab] = cap.get(lab, 0) + 1
        keep.append(r)
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in ex.values():
        e.load()
    embs, labels = [], []
    for r in keep:
        img = r.get("image") or r["images"][0]
        vec = []
        for name, e in ex.items():
            b = e.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            vec.append(np.asarray(v, dtype=np.float32))
        v = np.concatenate(vec)
        v = v / (np.linalg.norm(v) + 1e-8)
        embs.append(v)
        labels.append(r["label"])
    np.savez(os.path.join(OUT, el + ".npz"), emb=np.stack(embs),
             labels=np.array(labels), paths=np.array([ex["clip"].probe_path if hasattr(ex["clip"], "probe_path") else ""]))
    print("%-14s index %d" % (el, len(embs)), flush=True)


if __name__ == "__main__":
    for el in ELS:
        try:
            run(el)
        except Exception as e:
            print("FAIL", el, type(e).__name__, str(e)[:150], flush=True)
