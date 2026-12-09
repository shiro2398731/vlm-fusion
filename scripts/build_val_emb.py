# -*- coding: utf-8 -*-
"""预提验证集嵌入（GPU），供检索评估只调 API。"""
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
OUT = r"C:\vlm-fusion\outputs\retrieval_val"
os.makedirs(OUT, exist_ok=True)
ELS = ["gpm_nt", "wave", "coral_dhw"]


def run(el):
    p = os.path.join(LF, "train_%s_json_val.json" % el)
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    ex = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
    }
    for e in ex.values():
        e.load()
    embs = []
    for r in rows:
        img = r.get("image") or r["images"][0]
        vec = []
        for name, e in ex.items():
            b = e.extract(FeatureBundle(element=el, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            vec.append(np.asarray(v, dtype=np.float32))
        v = np.concatenate(vec)
        v = v / (np.linalg.norm(v) + 1e-8)
        embs.append(v)
    np.savez(os.path.join(OUT, el + ".npz"), emb=np.stack(embs),
             images=np.array([r.get("image") or r["images"][0] for r in rows]),
             labels=np.array([r["label"] for r in rows]))
    print(el, len(rows), flush=True)


if __name__ == "__main__":
    for el in ELS:
        run(el)
