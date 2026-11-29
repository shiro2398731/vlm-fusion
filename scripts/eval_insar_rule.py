# -*- coding: utf-8 -*-
"""InSAR 数值规则验证：用 raw 链路的位移值直接判等级。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pipeline import ElementPipeline

API = "http://127.0.0.1:8078"
ROWS = r"C:\vlmdisaster\outputs\e2e_insar\pair_result.json"
OUT = r"C:\vlm-fusion\docs\insar_rule_eval.json"

RULES = {
    "ground_subsidence": {"field": "median_mm", "abs": True,
                          "bands": [{"max": 5.0, "label": "stable"}, {"label": "subsidence"}]},
    "groundwater_overuse": {"field": "median_mm", "abs": True,
                            "bands": [{"max": 5.0, "label": "stable"},
                                      {"max": 10.0, "label": "slight_subsidence"},
                                      {"label": "obvious_subsidence"}]},
}

rows = json.load(open(ROWS, encoding="utf-8"))
res = {}
for el in RULES:
    sub = [r for r in rows if r["element"] == el]
    cfg = {"element": el, "numeric": {"extractor": "none"},
           "visual": {"extractor": "none"}, "semantic": {"extractor": "none"},
           "fusion": {"mode": ["decision"], "rule": RULES[el]}}
    p = ElementPipeline(cfg)
    ok = base = 0
    for r in sub:
        img = os.path.join(r"C:\vlmdisaster\outputs\e2e_insar", r["image"])
        out = p.run(img, API, el, {"median_mm": r["truth_mm"]})
        pred = out["prediction"]
        hit = pred.get("severity") == r["truth_label"]
        ok += hit
        base += (r.get("model_severity") == r["truth_label"])
        print("%-20s %-34s truth %-18s rule %-18s src %-5s %s" % (
            el, r["image"], r["truth_label"], pred.get("severity"),
            pred.get("severity_source"), "OK" if hit else "MISS"), flush=True)
    res[el] = {"n": len(sub), "rule_ok": ok, "baseline_ok": base}
    print("%-20s rule %d/%d  baseline %d/%d" % (el, ok, len(sub), base, len(sub)), flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", OUT)
