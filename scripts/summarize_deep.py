# -*- coding: utf-8 -*-
"""汇总深度融合网络结果（deep vs stack vs baseline）。"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = r"C:\vlm-fusion\outputs\four_groups"
DOCS = r"C:\vlm-fusion\docs"
base = {}
for f in glob.glob(os.path.join(D, "*_baseline.json")):
    el = os.path.basename(f)[:-len("_baseline.json")]
    base[el] = json.load(open(f, encoding="utf-8"))
stack = {}
for f in glob.glob(os.path.join(DOCS, "stacking_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    stack[j["element"]] = j.get("stacking_acc")

rows = []
for f in glob.glob(os.path.join(DOCS, "deep_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    el = j["element"]
    b = base.get(el) or {}
    n = b.get("n") or 0
    bl = 100.0 * b.get("sev_ok", 0) / n if n else None
    rows.append((el, j.get("val_acc"), stack.get(el), bl))
rows.sort(key=lambda r: -(r[1] or 0))

lines = ["# 深度融合网络（三路嵌入）结果", "",
         "| 元素 | deep val | stack val | baseline |", "|---|--:|--:|--:|"]
for el, a, s, bl in rows:
    lines.append("| %s | %.1f%% | %s | %s |" % (
        el, a, ("%.1f%%" % s) if s is not None else "-",
        ("%.1f%%" % bl) if bl is not None else "-"))
lines.append("")
lines.append("共 %d 个元素训练了深度融合网络。" % len(rows))
open(os.path.join(DOCS, "deep_results.md"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[:6]))
print("wrote docs/deep_results.md")
