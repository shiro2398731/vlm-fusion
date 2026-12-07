# -*- coding: utf-8 -*-
"""对门控退化的元素加强正则重训（复用 train_gate_tune 的函数与数据管线）。"""
import sys

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import scripts.train_gate_tune as T

T.GRID = [(2.0, 0.10, 0.50), (1.0, 0.05, 0.50), (2.0, 0.20, 1.00)]
T.OUT = r"C:\vlm-fusion\outputs\fusion_nets_gate_bal"
T.DOCS = r"C:\vlm-fusion\outputs\gate_bal_docs"
import os
os.makedirs(T.OUT, exist_ok=True)
os.makedirs(T.DOCS, exist_ok=True)

ELS = ["drought_grace", "flood_opt", "flood_precip_global", "heatwave_lst", "iod"]
for el in ELS:
    try:
        T.run_el(el)
    except Exception as e:
        print("FAIL", el, type(e).__name__, str(e)[:200], flush=True)
