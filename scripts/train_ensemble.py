# -*- coding: utf-8 -*-
"""deep + stack 概率集成：逐元素在 val 上比较 deep / stack / ensemble。"""
import glob, json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
STACK_DIR = r"C:\vlm-fusion\outputs\stackers"
ENS_DIR = r"C:\vlm-fusion\outputs\ensembles"
DOCS = r"C:\vlm-fusion\docs"
W_DEEP = 0.5
os.makedirs(ENS_DIR, exist_ok=True)

from fusion.net import DeepFusion
from features.base import FeatureBundle
from features.extractors import ClipProbeExtractor, ResNetProbeExtractor, DinoProbeExtractor


def val_rows(el):
    p = os.path.join(VAL_DIR, "train_%s_json_val.json" % el)
    if not os.path.exists(p):
        return []
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    if os.environ.get("FULL_VAL") == "1":
        return rows
    by = {}
    for r in rows:
        by.setdefault(r.get("label"), []).append(r)
    return [r for lab in sorted(by) for r in by[lab][:2]]


def main():
    els = sys.argv[1:] or sorted(
        os.path.basename(p)[:-8] for p in glob.glob(os.path.join(NET_DIR, "*_deep.pt")))
    summary = {}
    for el in els:
        net_p = os.path.join(NET_DIR, el + "_deep.pt")
        stk_p = os.path.join(STACK_DIR, el + "_stack.joblib")
        if not (os.path.exists(net_p) and os.path.exists(stk_p)):
            continue
        rows = val_rows(el)
        if not rows:
            continue
        ck = torch.load(net_p, map_location="cpu")
        labels = [str(x) for x in ck["labels"]]
        net = DeepFusion(ck["dims"], len(labels))
        net.load_state_dict(ck["state"]); net.eval()
        paths = ck.get("paths") or {}
        encs = {}
        for name, path in paths.items():
            if not path:
                continue
            if name == "clip":
                ex = ClipProbeExtractor(probe_path=path)
            elif name == "resnet":
                ex = ResNetProbeExtractor(probe_path=path)
            else:
                ex = DinoProbeExtractor(probe_path=path)
            ex.load()
            encs[name] = ex
        import joblib
        stk = joblib.load(stk_p)
        stk_labels = [str(x) for x in stk["labels"]]
        deep_ok = stk_ok = ens_ok = 0
        samples = []
        for r in rows:
            img = r.get("image") or r["images"][0]
            xs = []
            stk_vec = []
            for name, ex in encs.items():
                b = ex.extract(FeatureBundle(element=el, image_path=img))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
                sc = b.semantic_scores if name == "clip" else b.visual_scores
                stk_vec.extend([float((sc or {}).get(str(l), 0.0)) for l in ex.labels_probe])
            with torch.no_grad():
                dp = net.predict_proba(xs)[0].tolist()
            sp = stk["model"].predict_proba([stk_vec])[0]
            deep = {l: p for l, p in zip(labels, dp)}
            stack = {l: p for l, p in zip(stk_labels, sp)}
            samples.append((deep, stack, r.get("label")))
        n = len(rows)
        for deep, stack, truth in samples:
            deep_ok += max(deep, key=deep.get) == truth
            stk_ok += max(stack, key=stack.get) == truth
        best_w, best_ok = 0.5, -1
        for wi in range(21):
            w = wi / 20.0
            ok = 0
            for deep, stack, truth in samples:
                all_labels = set(deep) | set(stack)
                ens = {l: w * deep.get(l, 0.0) + (1 - w) * stack.get(l, 0.0) for l in all_labels}
                ok += max(ens, key=ens.get) == truth
            if ok > best_ok:
                best_ok, best_w = ok, w
        ens_ok = best_ok
        res = {"element": el, "n": n,
               "deep_ok": deep_ok, "stack_ok": stk_ok, "ensemble_ok": ens_ok,
               "best_w_deep": best_w,
               "deep_acc": round(100.0 * deep_ok / n, 2),
               "stack_acc": round(100.0 * stk_ok / n, 2),
               "ensemble_acc": round(100.0 * ens_ok / n, 2)}
        json.dump(res, open(os.path.join(DOCS, "ensemble_%s.json" % el), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump({"net": net_p, "stacker": stk_p, "w_deep": best_w,
                   "labels": sorted(set(labels) | set(stk_labels))},
                  open(os.path.join(ENS_DIR, el + ".json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        summary[el] = res
        print("%-18s deep %d/%d stack %d/%d ens %d/%d" % (
            el, deep_ok, n, stk_ok, n, ens_ok, n), flush=True)
    json.dump(summary, open(r"C:\vlm-fusion\outputs\ensemble_summary.json", "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", len(summary), "elements")


if __name__ == "__main__":
    main()
