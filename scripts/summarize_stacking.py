# -*- coding: utf-8 -*-
"""汇总全部 stacking 结果，按提升排序。"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rows = []
for f in glob.glob(r"C:\vlm-fusion\docs\stacking_*.json"):
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    el = j.get("element")
    acc = j.get("stacking_acc")
    bl = j.get("baseline_sev")
    if not el or acc is None or bl is None:
        continue
    stk = os.path.exists(os.path.join(r"C:\vlm-fusion\outputs\stackers", el + "_stack.joblib"))
    rows.append((el, j.get("val_n"), acc, bl, round(float(acc) - float(bl), 1), stk))

rows.sort(key=lambda r: -r[4])
lines = ["# 全量特征层堆叠结果", "",
         "| 元素 | val n | 堆叠 | baseline | 提升 | stacker |", "|---|--:|--:|--:|--:|:--:|"]
for el, n, acc, bl, d, stk in rows:
    lines.append("| %s | %s | %.1f%% | %.1f | %+.1f | %s |" % (el, n, acc, bl, d, "有" if stk else "-"))
lines.append("")
lines.append("共 %d 个元素；stacker 已生成 %d 个。" % (len(rows), sum(1 for r in rows if r[5])))
open(r"C:\vlm-fusion\docs\stacking_all.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[-4:]))
print("wrote docs/stacking_all.md")
