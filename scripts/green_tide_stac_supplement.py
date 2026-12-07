# -*- coding: utf-8 -*-
"""多日期绿潮 clean_water 补样本：STAC 场景 + COG 窗口读取。"""
import datetime
import importlib.util
import json
import os
import random
import shutil
import sys

import numpy as np
import rasterio
import requests
from rasterio.windows import Window

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "30")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "1")
ROOT = r"C:\vlmdisaster"
spec = importlib.util.spec_from_file_location(
    "gt", os.path.join(ROOT, "src", "preprocess", "sentinel2_green_tide_render.py"))
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)

LF = os.path.join(ROOT, "LLaMA-Factory", "data")
TRAIN = os.path.join(LF, "train_green_tide_json.json")
BACKUP = os.path.join(LF, "train_green_tide_json.backup_before_clean.json")
HOLD = r"C:\vlm-fusion\outputs\green_tide_clean_holdout.json"
STAC = "https://earth-search.aws.element84.com/v1/search"
TARGET_TRAIN = 30
TARGET_HOLD = 10
MAX_PER_SCENE = 4
WIN = 256


def query():
    feats = []
    for year in range(2020, 2025):
        body = {"collections": ["sentinel-2-l2a"],
                "bbox": [119.0, 34.0, 123.0, 37.0],
                "datetime": "%d-05-01T00:00:00Z/%d-09-30T23:59:59Z" % (year, year),
                "limit": 15, "query": {"eo:cloud_cover": {"lt": 35}}}
        try:
            r = requests.post(STAC, json=body, timeout=90,
                              proxies={"http": None, "https": None})
            feats.extend(r.json().get("features", []))
        except Exception as e:
            print("STAC fail", year, str(e)[:100], flush=True)
    seen, out = set(), []
    for f in feats:
        parts = f["id"].split("_")
        key = (parts[1], parts[2]) if len(parts) >= 3 else f["id"]
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def read_win(ds, w, scale=1):
    ww = Window(w.col_off / scale, w.row_off / scale, w.width / scale, w.height / scale)
    a = ds.read(1, window=ww, boundless=True, fill_value=0).astype("float32") / 10000.0
    if scale > 1:
        a = np.repeat(np.repeat(a, int(scale), axis=0), int(scale), axis=1)[:w.height, :w.width]
    return a


def scene_clean(item, budget):
    a = item["assets"]
    urls = {k: a[k]["href"] for k in ("red", "nir", "swir16", "scl")}
    out = []
    try:
        src = {k: rasterio.open(u) for k, u in urls.items()}
    except Exception:
        return out
    try:
        h, w = src["red"].height, src["red"].width
        rng = random.Random(20261207)
        cache = []
        vals = []
        tries = 0
        while len(cache) < 4 and tries < 20:
            tries += 1
            win = Window(rng.randrange(0, w - WIN), rng.randrange(0, h - WIN), WIN, WIN)
            try:
                scl = np.repeat(np.repeat(src["scl"].read(1, window=Window(
                    win.col_off / 2, win.row_off / 2, win.width / 2, win.height / 2),
                    boundless=True, fill_value=0), 2, axis=0), 2, axis=1)[:WIN, :WIN]
                water = scl == 6
                if water.mean() < 0.5:
                    continue
                red = read_win(src["red"], win)
                nir = read_win(src["nir"], win)
                swir = read_win(src["swir16"], win, scale=2)
            except Exception:
                continue
            fai = gt.fai_of(red, nir, swir)
            cache.append((win, fai, water))
            vals.append(fai[water])
        if not vals:
            return out
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if v.size < 5000:
            return out
        thr = float(np.median(v) + 2.0 * np.std(v))
        stamp = item["id"].split("_")[1] + "_" + item["id"].split("_")[2]
        for win, fai, water in cache:
            lab, frac = gt.grade_of(fai, water, thr)
            if lab != "clean_water":
                continue
            tag = "%s_%d_%d" % (stamp, int(win.row_off), int(win.col_off))
            p1 = os.path.join(gt.IMG_DIR, "%s_fai.png" % tag)
            gt.render_fai(fai, water, p1, tag, lab, frac, thr)
            rec = {"image": os.path.basename(p1), "stem": tag, "label": lab,
                   "product": "intrinsic_fai", "frac_above": round(frac, 4),
                   "threshold": round(thr, 5), "date": item["properties"].get("datetime", "")[:10],
                   "conversations": [
                       {"from": "human", "value": "<image>" + gt.PROMPT_FAI},
                       {"from": "gpt", "value": json.dumps(gt.ANS[lab], ensure_ascii=False)}]}
            out.append(rec)
            budget[0] += 1
            if len(out) >= MAX_PER_SCENE or budget[0] >= TARGET_TRAIN + TARGET_HOLD:
                return out
    finally:
        for d in src.values():
            d.close()
    return out


if __name__ == "__main__":
    rows = json.load(open(TRAIN, encoding="utf-8"))
    have = {r.get("stem") for r in rows}
    feats = query()
    print("scenes", len(feats), flush=True)
    train_add, hold_add = [], []
    budget = [0]
    for f in feats:
        recs = scene_clean(f, budget)
        for r in recs:
            if r["stem"] in have:
                continue
            if len(hold_add) < TARGET_HOLD:
                hold_add.append(r)
            else:
                train_add.append(r)
        print("%-32s +%d total=%d" % (f["id"], len(recs), budget[0]), flush=True)
        if budget[0] >= TARGET_TRAIN + TARGET_HOLD:
            break
    if not os.path.exists(BACKUP):
        shutil.copy(TRAIN, BACKUP)
    rows.extend(train_add)
    json.dump(rows, open(TRAIN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(hold_add, open(HOLD, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("added train", len(train_add), "hold", len(hold_add), "total", len(rows), flush=True)
