# -*- coding: utf-8 -*-
"""逐元素在完整 val 上做 deep+stack 加权集成搜索。

用法: python scripts/tune_ensemble_per_element.py green_tide [other...]
"""
import glob, json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
STACK_DIR = r"C:\vlm-fusion\outputs\stackers"
OUT = r"C:\vlm-fusion\docs\ensemble_tuned.json"

try:
    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)
    from fusion.net import DeepFusion
    import joblib

    def rows_of(el):
        p = os.path.join(VAL_DIR, "train_%s_json_val.json" % el)
        rows = [r for r in json.load(open(p, encoding="utf-8"))
                if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
        by = {}
        for r in rows:
            by.setdefault(r.get("label"), []).append(r)
        return [r for lab in sorted(by) for r in by[lab]]

    def feats(el, img):
        bundle = FeatureBundle(element=el, image_path=img)
        xs, names = [], []
        for name, path in PATHS[el].items():
            if not path:
                continue
            if name == "clip":
                ex = ClipProbeExtractor(probe_path=path)
            elif name == "resnet":
                ex = ResNetProbeExtractor(probe_path=path)
            else:
                ex = DinoProbeExtractor(probe_path=path)
            ex.load()
            b = ex.extract(bundle)
            xs.append(np.asarray(b.semantic_vector if name == "clip" else b.visual_vector,
                                 dtype=np.float32))
            names.append(name)
        return xs

    els = sys.argv[1:] or ["green_tide"]
    PATHS = {}
    for el in els:
        ck = torch.load(os.path.join(NET_DIR, el + "_deep.pt"), map_location="cpu")
        PATHS[el] = ck.get("paths") or {}

    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    for el in els:
        ck = torch.load(os.path.join(NET_DIR, el + "_deep.pt"), map_location="cpu")
        labels = [str(x) for x in ck["labels"]]
        net = DeepFusion(ck["dims"], len(labels), hidden=ck.get("hidden", 256))
        net.load_state_dict(ck["state"]); net.eval()
        st = joblib.load(os.path.join(STACK_DIR, el + "_stack.joblib"))
        if isinstance(st, dict):
            stack = st["model"]; sl = list(st["labels"])
        else:
            stack = st; sl = list(stack.classes_)
        rows = rows_of(el)
        deep_p, stack_p, y = [], [], []
        for r in rows:
            img = r.get("image") or r["images"][0]
            xs = feats(el, img)
            with torch.no_grad():
                _, f = net([torch.tensor(x).reshape(1, -1) for x in xs])
                pr = torch.softmax(f, -1)[0].cpu().numpy()
            deep_p.append(pr)
            sp = np.asarray(stack.predict_proba([np.concatenate([xs[0], xs[1], xs[2]])])[0],
                            dtype=np.float32)
            stack_p.append(sp)
            y.append(r.get("label"))
        best = (-1, 0.5)
        # deep/stack 概率列顺序不同：统一用各自 top 概率+标签组合
        def top_label(pr, labs):
            return labs[int(np.argmax(pr))]
        for w in np.arange(0, 1.001, 0.05):
            ok = 0
            for i, r in enumerate(rows):
                if w == 0:
                    pred = top_label(stack_p[i], sl)
                elif w == 1:
                    pred = top_label(deep_p[i], labels)
                else:
                    s = {}
                    for lab, p in zip(labels, deep_p[i]):
                        s[lab] = s.get(lab, 0) + w * p
                    for lab, p in zip(sl, stack_p[i]):
                        s[lab] = s.get(lab, 0) + (1 - w) * p
                    pred = max(s, key=s.get)
                ok += pred == r.get("label")
            if ok > best[0]:
                best = (ok, float(w))
        d_ok = sum(top_label(deep_p[i], labels) == r.get("label") for i, r in enumerate(rows))
        s_ok = sum(top_label(stack_p[i], sl) == r.get("label") for i, r in enumerate(rows))
        res[el] = {"n": len(rows), "deep_ok": int(d_ok), "stack_ok": int(s_ok),
                   "best_w_deep": best[1], "best_ok": best[0]}
        print("%-18s n=%d deep %d stack %d best w=%.2f -> %d (%.1f%%)" % (
            el, len(rows), d_ok, s_ok, best[1], best[0], 100.0 * best[0] / len(rows)), flush=True)
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
except Exception as e:
    print("TUNE FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("done")
