# -*- coding: utf-8 -*-
"""绿潮 clean_water 补样本：用现有 Sentinel-2 场景追加负样本（可恢复）。"""
import importlib.util
import json
import os
import shutil
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\vlmdisaster"
SPEC = os.path.join(ROOT, "src", "preprocess", "sentinel2_green_tide_render.py")
spec = importlib.util.spec_from_file_location("gt_render", SPEC)
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)

LF = os.path.join(ROOT, "LLaMA-Factory", "data")
TRAIN = os.path.join(LF, "train_green_tide_json.json")
BACKUP = os.path.join(LF, "train_green_tide_json.backup_before_clean.json")
HOLD = r"C:\vlm-fusion\outputs\green_tide_clean_holdout.json"
TARGET_TRAIN = 50
TARGET_HOLD = 15

zips = sorted(__import__("glob").glob(os.path.join(gt.RAW, "*.zip")))
if not zips:
    raise SystemExit("no sentinel2 zip")
zp = zips[0]
print("scene", os.path.basename(zp), flush=True)

rows = json.load(open(TRAIN, encoding="utf-8"))
have = {r.get("stem") for r in rows}
b02, b03, b04, b08, b11, scl = gt.load_bands(zp)
fai = gt.fai_of(b04, b08, b11)
water = gt.water_mask(b02, b03, b04, scl)
thr, med = gt.adaptive_threshold(fai, water)
print("threshold", thr, "water frac %.2f" % water.mean(), flush=True)
h, w = fai.shape
step = gt.WIN // 2
wins = [(y0, x0) for y0 in range(0, h - gt.WIN + 1, step)
        for x0 in range(0, w - gt.WIN + 1, step)]
print("windows", len(wins), flush=True)

train_add, hold_add = [], []
for (y0, x0) in wins:
    if len(train_add) >= TARGET_TRAIN and len(hold_add) >= TARGET_HOLD:
        break
    sl = (slice(y0, y0 + gt.WIN), slice(x0, x0 + gt.WIN))
    f_w, w_w = fai[sl], water[sl]
    lab, frac = gt.grade_of(f_w, w_w, thr)
    if lab != "clean_water":
        continue
    tag = "A20240830T023551_%d_%d" % (y0, x0)
    if tag in have:
        continue
    p1 = os.path.join(gt.IMG_DIR, "%s_fai.png" % tag)
    gt.render_fai(f_w, w_w, p1, tag, lab, frac, thr)
    rec = {"image": os.path.basename(p1), "stem": tag, "label": lab,
           "product": "intrinsic_fai", "frac_above": round(frac, 4),
           "threshold": round(thr, 5),
           "conversations": [
               {"from": "human", "value": "<image>" + gt.PROMPT_FAI},
               {"from": "gpt", "value": json.dumps(gt.ANS[lab], ensure_ascii=False)}]}
    if len(hold_add) < TARGET_HOLD:
        hold_add.append(rec)
    else:
        train_add.append(rec)
    have.add(tag)

if not os.path.exists(BACKUP):
    shutil.copy(TRAIN, BACKUP)
rows.extend(train_add)
json.dump(rows, open(TRAIN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(hold_add, open(HOLD, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("added train", len(train_add), "holdout", len(hold_add),
      "train total", len(rows), flush=True)
