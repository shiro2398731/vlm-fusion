# -*- coding: utf-8 -*-
"""OLCI 300m 扫描：下载若干事件日期影像，统计窗口 P90 与 heavy。"""
import datetime
import json
import os
import sys

import earthaccess
import numpy as np
from netCDF4 import Dataset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = r"C:\vlmdisaster\data\raw\olci"
RES = r"C:\vlm-fusion\outputs\olci_scan.json"
BBOX = (119.0, 34.0, 123.0, 37.0)
WIN = 64
STRIDE = 32
DATES = ["2020-08-14", "2021-07-20", "2021-09-01", "2022-07-26", "2022-08-09",
         "2023-08-01", "2024-07-28", "2025-08-04"]
SHORT = ["OLCIS3A_L2_EFR_OC", "OLCIS3B_L2_EFR_OC"]


def scan_file(p):
    ds = Dataset(p)
    chl = np.ma.filled(ds.groups["geophysical_data"].variables["chlor_a"][:].astype("float32"), np.nan)
    lat = np.array(ds.groups["navigation_data"].variables["latitude"][:])
    lon = np.array(ds.groups["navigation_data"].variables["longitude"][:])
    m = (lat >= 34) & (lat <= 37) & (lon >= 119) & (lon <= 123)
    arr = np.where(m & np.isfinite(chl) & (chl > 0) & (chl < 200), chl, np.nan)
    best = 0.0
    heavy = 0
    if np.isfinite(arr).sum() == 0:
        return best, heavy
    h, w = arr.shape
    ys = range(0, h - WIN + 1, STRIDE)
    xs = range(0, w - WIN + 1, STRIDE)
    for y0 in ys:
        for x0 in xs:
            win = arr[y0:y0 + WIN, x0:x0 + WIN]
            if np.isfinite(win).mean() < 0.5:
                continue
            v = float(np.nanpercentile(win, 90))
            best = max(best, v)
            if v >= 20:
                heavy += 1
    return best, heavy


if __name__ == "__main__":
    earthaccess.login(strategy="environment")
    out = []
    for d in DATES:
        found = None
        for sn in SHORT:
            try:
                r = earthaccess.search_data(short_name=sn, bounding_box=BBOX,
                                            temporal=(d, d), count=1)
            except Exception:
                r = []
            if r:
                found = (sn, r)
                break
        if not found:
            print(d, "no granule", flush=True)
            out.append({"date": d, "status": "no granule"})
            continue
        sn, r = found
        try:
            files = earthaccess.download(r, OUT)
        except Exception as e:
            print(d, "download fail", type(e).__name__, str(e)[:100], flush=True)
            out.append({"date": d, "status": "download fail"})
            continue
        if not files:
            print(d, "no file", flush=True)
            continue
        try:
            best, heavy = scan_file(files[0])
            print("%s %s max_p90=%.1f heavy_windows=%d" % (d, sn, best, heavy), flush=True)
            out.append({"date": d, "sensor": sn, "file": os.path.basename(files[0]),
                        "max_p90": round(best, 2), "heavy": heavy})
        except Exception as e:
            print(d, "scan fail", type(e).__name__, str(e)[:100], flush=True)
            out.append({"date": d, "status": "scan fail"})
    json.dump(out, open(RES, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", RES, flush=True)
