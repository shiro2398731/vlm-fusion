# -*- coding: utf-8 -*-
"""日期干净元素的外部复核：baseline vs 32 元素配置（stack/规则）。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pipeline import ElementPipeline

CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
VAL = r"C:\vlmdisaster\LLaMA-Factory\data"
API = "http://127.0.0.1:8078"
ELS = ["enso", "iod", "marine_heatwave", "flare", "earthquake_def", "wave",
       "groundwater_overuse"]
OUT = r"C:\vlm-fusion\docs\external_clean_stack.json"

base_cfg = lambda el: {"element": el, "numeric": {"extractor": "none"},
                       "visual": {"extractor": "none"},
                       "semantic": {"extractor": "none"},
                       "fusion": {"mode": ["text", "image"]}}
res = {}
for el in ELS:
    path = None
    for suffix in ("_hold_json_val.json", "_json_val.json"):
        p = os.path.join(VAL, "train_%s%s" % (el, suffix))
        if os.path.exists(p):
            path = p
            break
    if not path:
        print(el, "no val"); continue
    rows = [r for r in json.load(open(path, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    by = {}
    for r in rows:
        by.setdefault(r.get("label"), []).append(r)
    picked = [r for lab in sorted(by) for r in by[lab][:2]]
    pb = ElementPipeline(base_cfg(el))
    pf = ElementPipeline.from_yaml(CFG, el)
    okb = okf = 0
    for r in picked:
        img = r.get("image") or r["images"][0]
        stats = {k: r[k] for k in ("median_mm",) if isinstance(r.get(k), (int, float))}
        ob = pb.run(img, API, el, stats)
        of = pf.run(img, API, el, stats)
        vb = (ob["prediction"].get("prediction") or ob["prediction"]).get("severity")
        ofp = of["prediction"]
        vf = (ofp.get("prediction") or ofp).get("severity")
        okb += vb == r.get("label")
        okf += vf == r.get("label")
    res[el] = {"file": os.path.basename(path), "n": len(picked),
               "baseline": okb, "config": okf}
    print("%-20s baseline %d/%d  config %d/%d  (%s)" % (
        el, okb, len(picked), okf, len(picked), os.path.basename(path)), flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", OUT)
