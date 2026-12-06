# -*- coding: utf-8 -*-
"""细扫 ERDDAP 叶绿素：步长 32，收集 P90>=20 的窗口。"""
import datetime
import glob
import json
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW = r"C:\vlmdisaster\data\raw\01_optical_vnir\chla_erddap"
OUT = r"C:\vlm-fusion\outputs\heavy_windows.json"
WIN = 64
STRIDE = 32
MIN_VALID = 0.5
MAX_PER_DAY = 8


def scan(f):
    ds = Dataset(f)
    chl = np.ma.filled(np.array(ds.variables["chlor_a"][:], dtype="float32"), -999.0)
    times = ds.variables["time"][:]
    lat = np.array(ds.variables["latitude"][:], dtype="float64")
    lon = np.array(ds.variables["longitude"][:], dtype="float64")
    hits = []
    for i in range(chl.shape[0]):
        arr = np.where((chl[i, 0] < 0) | (chl[i, 0] > 200), np.nan, chl[i, 0])
        if arr.shape[0] < WIN or arr.shape[1] < WIN:
            continue
        view = np.lib.stride_tricks.sliding_window_view(arr, (WIN, WIN))[::STRIDE, ::STRIDE]
        gh, gw = view.shape[:2]
        win = view.reshape(gh * gw, WIN * WIN)
        valid = np.isfinite(win).mean(1) >= MIN_VALID
        if not valid.any():
            continue
        p = np.full(gh * gw, -1.0, dtype="float32")
        p[valid] = np.nanpercentile(win[valid], 90, axis=1)
        cand = np.where(p >= 20.0)[0]
        if len(cand) == 0:
            continue
        cand = cand[np.argsort(-p[cand])][:MAX_PER_DAY]
        stamp = datetime.datetime.fromtimestamp(float(times[i]), datetime.timezone.utc).strftime("%Y%m%d")
        for k in cand:
            r, c = int(k // gw), int(k % gw)
            hits.append({"stamp": stamp, "p90": round(float(p[k]), 2),
                         "r": r * STRIDE, "c": c * STRIDE,
                         "lat": round(float(lat[min(r * STRIDE + WIN // 2, len(lat) - 1)]), 3),
                         "lon": round(float(lon[min(c * STRIDE + WIN // 2, len(lon) - 1)]), 3)})
    return hits


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(RAW, "chla_*.nc")))
    allhits = []
    for k, f in enumerate(files):
        try:
            allhits.extend(scan(f))
        except Exception as e:
            print("FAIL", os.path.basename(f), type(e).__name__, str(e)[:120], flush=True)
        if k % 4 == 0:
            print("%d/%d hits=%d" % (k, len(files), len(allhits)), flush=True)
    json.dump(allhits, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    days = len({h["stamp"] for h in allhits})
    print("hits", len(allhits), "days", days, "->", OUT, flush=True)
