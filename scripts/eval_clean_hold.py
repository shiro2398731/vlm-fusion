# -*- coding: utf-8 -*-
"""按日期不重叠的 hold 集评测（每类 2 张），输出干净口径。"""
import glob
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import yaml

from pipeline import ElementPipeline

VAL = r"C:\vlmdisaster\LLaMA-Factory\data"
CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
OUT = r"C:\vlm-fusion\docs\clean_hold_eval.json"
API = "http://127.0.0.1:8078"

cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
els = [k for k, v in cfg.items() if isinstance(v, dict) and v.get("enabled")]
res, ok_all, n_all = {}, 0, 0
for el in els:
    cands = sorted(glob.glob(os.path.join(VAL, "train_%s_hold*json_val.json" % el)))
    if not cands:
        continue
    p = os.path.join(VAL, cands[0])
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    by = {}
    for r in rows:
        by.setdefault(r.get("label"), []).append(r)
    picked = [r for lab in sorted(by) for r in by[lab][:2]]
    pipe = ElementPipeline.from_yaml(CFG, el)
    ok = n = 0
    for r in picked:
        img = r.get("image") or r["images"][0]
        try:
            out = pipe.run(img, API, el, {})
        except Exception as e:
            print(el, "ERR", str(e)[:80])
            continue
        pred = out["prediction"].get("prediction") or out["prediction"]
        n += 1
        ok += pred.get("severity") == r.get("label")
    res[el] = {"n": n, "ok": ok}
    ok_all += ok
    n_all += n
    print("%-20s %d/%d" % (el, ok, n), flush=True)

res["__summary__"] = {"ok": ok_all, "n": n_all, "elements": len(res)}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("CLEAN HOLD TOTAL %d/%d" % (ok_all, n_all))
