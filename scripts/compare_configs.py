# -*- coding: utf-8 -*-
"""对比两份 config_eval.json（阈值/配置版本）。"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

if len(sys.argv) >= 3:
    a_path, b_path = sys.argv[1], sys.argv[2]
else:
    a_path = r"C:\vlm-fusion\docs\config_eval.json"
    b_path = r"C:\vlm-fusion\docs\config_eval_gate.json"

a = json.load(open(a_path, encoding="utf-8"))["elements"]
b = json.load(open(b_path, encoding="utf-8"))["elements"]

common = sorted(set(a) & set(b))
better = worse = same = 0
rows = []
for el in common:
    ok_a, n_a = a[el]["ok"], a[el]["n"]
    ok_b, n_b = b[el]["ok"], b[el]["n"]
    if n_a != n_b:
        continue
    d = ok_b - ok_a
    if d > 0:
        better += 1
    elif d < 0:
        worse += 1
    else:
        same += 1
    if d != 0:
        rows.append((el, ok_a, ok_b, n_a))

ta = sum(a[e]["ok"] for e in common)
na = sum(a[e]["n"] for e in common)
tb = sum(b[e]["ok"] for e in common)
nb = sum(b[e]["n"] for e in common)
print("A %s  %d/%d" % (a_path, ta, na))
print("B %s  %d/%d" % (b_path, tb, nb))
print("elements: better %d, worse %d, same %d" % (better, worse, same))
for r in rows:
    print("  %-18s %d -> %d / %d" % r)
