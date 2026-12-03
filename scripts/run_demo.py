# -*- coding: utf-8 -*-
"""演示脚本：对若干元素各取 hold 图，跑 基线 vs 融合，输出对照 JSON + HTML。

用法: python scripts/run_demo.py
服务需在 8078 运行（/api/predict）。
"""
import json
import os
import sys

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
OUT_JSON = r"C:\vlm-fusion\outputs\demo_results.json"
OUT_HTML = r"C:\vlm-fusion\docs\演示结果.html"
API = "http://127.0.0.1:8078/api/predict"

# 覆盖 4 种模式 + 一个被融合纠正的例子
DEMO = [("gpm_nt", "deep"), ("coral_dhw", "stack"), ("snowstorm", "deep"),
        ("uvai_dust", "stack"), ("drought_grace", "text")]


def rows_of(el):
    p = os.path.join(VAL_DIR, "train_%s_json_val.json" % el)
    rows = [r for r in json.load(open(p, encoding="utf-8"))
            if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
    return rows[:2]


def run(el, img, fusion):
    with open(img, "rb") as f:
        r = requests.post(API, files={"file": f},
                          data={"element": el, "fusion": "1" if fusion else "0"},
                          timeout=600)
    j = r.json()
    pr = j.get("prediction") or {}
    return {"severity": pr.get("severity"), "source": pr.get("severity_source"),
            "base": pr.get("base_severity"), "error": pr.get("fusion_error")}


def main():
    out = []
    for el, mode in DEMO:
        for r in rows_of(el):
            img = r.get("image") or r["images"][0]
            base = run(el, img, False)
            fused = run(el, img, True)
            out.append({"element": el, "mode": mode, "image": img,
                        "truth": r.get("label"), "baseline": base, "fusion": fused})
            print("%-16s truth=%-14s base=%-14s fusion=%-14s src=%s" % (
                el, r.get("label"), base["severity"], fused["severity"],
                fused["source"]), flush=True)
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    html = ["<html><meta charset='utf-8'><body>",
            "<h2>v2 演示结果（基线 vs 融合）</h2>",
            "<table border='1' cellpadding='6'><tr><th>元素</th><th>模式</th><th>真值</th>"
            "<th>基线</th><th>融合</th><th>来源</th><th>图</th></tr>"]
    for x in out:
        html.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
                    "<td><a href='file:///%s'>图</a></td></tr>" % (
                        x["element"], x["mode"], x["truth"], x["baseline"]["severity"],
                        x["fusion"]["severity"], x["fusion"]["source"],
                        x["image"].replace("\\", "/")))
    html += ["</table>", "<p>融合来源：deep/stack=融合层覆盖；qwen=融合置信不足时由大模型判读。</p>",
             "</body></html>"]
    open(OUT_HTML, "w", encoding="utf-8").write("\n".join(html))
    print("saved", OUT_JSON, OUT_HTML)


if __name__ == "__main__":
    main()
