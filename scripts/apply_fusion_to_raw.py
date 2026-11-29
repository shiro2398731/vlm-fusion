# -*- coding: utf-8 -*-
"""把 raw_workflow 的 rows（含物理统计量）+ 渲染图，接入融合 pipeline 评测。"""
import argparse, json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pipeline import ElementPipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--config", default=r"C:\vlm-fusion\configs\fusion_best.yaml")
    ap.add_argument("--stats-field", default="truth_mm")
    ap.add_argument("--stat-name", default="median_mm")
    ap.add_argument("--api", default="http://127.0.0.1:8078")
    ap.add_argument("--out", default=r"C:\vlm-fusion\docs\raw_fusion_eval.json")
    ap.add_argument("--label-map", default=None, help="真值标签别名映射 json 文件")
    a = ap.parse_args()

    lmap = json.load(open(a.label_map, encoding="utf-8")) if a.label_map else {}

    rows = json.load(open(a.rows, encoding="utf-8"))
    pipes = {}
    res = {}
    for r in rows:
        el = r["element"]
        if el not in pipes:
            pipes[el] = ElementPipeline.from_yaml(a.config, el)
        img = os.path.join(a.images, r["image"])
        stats = {}
        if a.stats_field in r and r[a.stats_field] is not None:
            stats[a.stat_name] = r[a.stats_field]
        out = pipes[el].run(img, a.api, el, stats)
        pred = out["prediction"]
        label = pred.get("severity")
        truth = lmap.get(r.get("truth_label"), r.get("truth_label"))
        res.setdefault(el, {"n": 0, "ok": 0, "rows": []})
        res[el]["n"] += 1
        res[el]["ok"] += (label == truth)
        res[el]["rows"].append({"image": r["image"], "truth": truth,
                                "final": label, "src": pred.get("severity_source")})
    for el, v in res.items():
        print("%-20s %d/%d" % (el, v["ok"], v["n"]))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", a.out)

if __name__ == "__main__":
    main()
