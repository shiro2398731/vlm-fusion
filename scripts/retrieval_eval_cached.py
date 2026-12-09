# -*- coding: utf-8 -*-
"""检索式附录评估（预提特征，只调 API，逐样本存档可续跑）。"""
import json
import os
import sys

import numpy as np
import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
IDX = r"C:\vlm-fusion\outputs\retrieval_index"
VAL = r"C:\vlm-fusion\outputs\retrieval_val"
API = "http://127.0.0.1:8078/api/predict"
EL = os.environ.get("RET_EL", "gpm_nt")
OUT = os.environ.get("RET_OUT", r"C:\vlm-fusion\docs\retrieval_full_%s.json" % EL)
K = 5


def predict(img, extra=""):
    with open(img, "rb") as f:
        data = {"element": EL, "fusion": "0"}
        if extra:
            data["extra_text"] = extra
        r = requests.post(API, data=data, files={"file": ("x.png", f, "image/png")}, timeout=60)
    d = r.json()
    p = d.get("prediction", d)
    return p.get("severity")


if __name__ == "__main__":
    idx = np.load(os.path.join(IDX, EL + ".npz"), allow_pickle=True)
    val = np.load(os.path.join(VAL, EL + ".npz"), allow_pickle=True)
    emb, labels = idx["emb"], [str(x) for x in idx["labels"]]
    state = {"element": EL, "n": 0, "base_ok": 0, "appendix_ok": 0, "details": []}
    if os.path.exists(OUT):
        try:
            state = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            pass
    done = {d["image"] for d in state.get("details", [])}
    total = len(val["emb"])
    for i in range(total):
        img = str(val["images"][i])
        if img in done:
            continue
        truth = str(val["labels"][i])
        sims = emb @ val["emb"][i]
        top = np.argsort(-sims)[:K]
        refs = "; ".join("%s (%.2f)" % (labels[j], float(sims[j])) for j in top)
        app = ("Reference cases retrieved from the training set by feature similarity: " + refs +
               ". Use them only as supporting reference; the image and measurements decide.")
        try:
            s0 = predict(img, "")
            s1 = predict(img, app)
        except Exception as e:
            print("skip", os.path.basename(img), type(e).__name__, flush=True)
            break
        state["n"] += 1
        state["base_ok"] += int(s0 == truth)
        state["appendix_ok"] += int(s1 == truth)
        state["details"].append({"image": img, "truth": truth, "base": s0, "appendix": s1})
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        if state["n"] % 10 == 0:
            print("progress", state["n"], "/", total, "base", state["base_ok"], "app", state["appendix_ok"], flush=True)
    print("STATE", total, state["n"], state["base_ok"], state["appendix_ok"], flush=True)
