# -*- coding: utf-8 -*-
"""新配置（stack）下的外部日期复核：GPM / haze / wave。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pipeline import ElementPipeline

CFG = r"C:\vlm-fusion\configs\fusion_best.yaml"
API = "http://127.0.0.1:8078"
res = {}

def run(el, items):
    p = ElementPipeline.from_yaml(CFG, el)
    ok = 0
    for img, truth in items:
        out = p.run(img, API, el, {})
        pred = out["prediction"]
        hit = pred.get("severity") == truth
        ok += hit
        print("%-14s %-44s truth %-14s pred %-14s %s" % (
            el, os.path.basename(img)[:44], truth, pred.get("severity"),
            "OK" if hit else "MISS"), flush=True)
    res[el] = {"n": len(items), "ok": ok}
    print("%s %d/%d" % (el, ok, len(items)), flush=True)

# GPM 外部两天
g = []
for fn, lab in (("gpmnt_20250910_2720_832.png", "heavy_rain"),
                ("gpmnt_20250910_0_0.png", "dry"),
                ("gpmnt_20250911_2720_800.png", "heavy_rain"),
                ("gpmnt_20250911_0_0.png", "dry")):
    g.append((r"C:\vlmdisaster\outputs\e2e_gpm_ext2\%s" % fn, lab))
run("gpm_nt", g)

# haze 外部日期
rows = json.load(open(r"C:\vlmdisaster\outputs\e2e_haze_2025_local\rows.json", encoding="utf-8"))
hz = [(os.path.join(r"C:\vlmdisaster\outputs\e2e_haze_2025_local", r["image"]), r["label"]) for r in rows]
run("haze", hz)

# wave hold（日期干净）
wp = r"C:\vlmdisaster\LLaMA-Factory\data\train_wave_hold_json_val.json"
if os.path.exists(wp):
    rows = [r for r in json.load(open(wp, encoding="utf-8")) if os.path.exists(r.get("image", ""))]
    run("wave", [(r["image"], r["label"]) for r in rows])

json.dump(res, open(r"C:\vlm-fusion\docs\external_stack.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("saved docs/external_stack.json")
