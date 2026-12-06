# -*- coding: utf-8 -*-
"""按配置做部署口径评测（逐元素保存，可断点续跑）。"""
import json
import os
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import yaml

from pipeline import ElementPipeline

API = "http://127.0.0.1:8078"
CFG = os.environ.get("VLM_FUSION_CONFIG", r"C:\vlm-fusion\configs\fusion_best.yaml")
VAL = r"C:\vlmdisaster\LLaMA-Factory\data"
OUT = os.environ.get("VLM_CONFIG_EVAL_OUT", r"C:\vlm-fusion\docs\config_eval.json")
M = int(os.environ.get("VLM_TEST_M", "2"))

cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
results = {}
if os.path.exists(OUT):
    try:
        results = json.load(open(OUT, encoding="utf-8")).get("elements", {})
    except Exception:
        results = {}


def save():
    ok = sum(v["ok"] for v in results.values())
    n = sum(v["n"] for v in results.values())
    json.dump({"elements": results, "total_ok": ok, "total_n": n},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return ok, n


for el, c in cfg.items():
    if not isinstance(c, dict) or not c.get("enabled") or el in results:
        continue
    p = os.path.join(VAL, "train_%s_json_val.json" % el)
    if not os.path.exists(p):
        continue
    recs = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    by = {}
    for r in recs:
        by.setdefault(r.get("label"), []).append(r)
    picked = [r for lab in sorted(by) for r in by[lab][:M]]
    pipe = ElementPipeline.from_yaml(CFG, el)
    ok = n = 0
    for r in picked:
        img = r.get("image") or r["images"][0]
        try:
            stats = {k: v for k, v in r.items() if isinstance(v, (int, float))}
            out = pipe.run(img, API, el, stats)
        except Exception:
            continue
        pred = out["prediction"].get("prediction") or out["prediction"]
        n += 1
        ok += pred.get("severity") == r.get("label")
    if n == 0 and picked:
        print("NO SERVER RESPONSE at", el, flush=True)
        sys.exit(2)
    results[el] = {"n": n, "ok": ok}
    total_ok, total_n = save()
    print("%-22s %d/%d  (running %d/%d)" % (el, ok, n, total_ok, total_n), flush=True)
    try:
        import gc
        import torch
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass

ok, n = save()
print("TOTAL %d/%d  elements %d" % (ok, n, len(results)))
