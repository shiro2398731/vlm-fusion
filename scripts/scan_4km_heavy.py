# -*- coding: utf-8 -*-
"""4km 叶绿素长序列扫描：找 P90>=20 的窗口（水华 heavy 可行性验证）。"""
import calendar
import datetime
import glob
import json
import os
import subprocess
import sys

import numpy as np
from netCDF4 import Dataset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW = r"C:\vlmdisaster\data\raw\01_optical_vnir\chla_4km"
OUT = r"C:\vlm-fusion\outputs\heavy_4km.json"
BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisVHNSQchlaDaily.nc"
LAT = (15.0, 42.0)
LON = (105.0, 130.0)
WIN = 64
STRIDE = 32
MIN_VALID = 0.5
YEARS = range(2023, 2026)
MONTHS = range(5, 10)


def ensure(y, m):
    p = os.path.join(RAW, "chla4_%04d%02d.nc" % (y, m))
    if os.path.exists(p) and os.path.getsize(p) > 1_000_000:
        return p
    d2 = calendar.monthrange(y, m)[1]
    url = ("%s?chlor_a[(%04d-%02d-01):1:(%04d-%02d-%02d)][(0.0)]"
           "[(%s):1:(%s)][(%s):1:(%s)]" % (BASE, y, m, y, m, d2,
                                           LAT[0], LAT[1], LON[0], LON[1]))
    part = p + ".part"
    subprocess.run(["curl.exe", "-g", "-L", "--noproxy", "*", "--ssl-no-revoke",
                    "--max-time", "900", "-s", "-o", part, url], capture_output=True)
    if os.path.exists(part) and os.path.getsize(part) > 1_000_000:
        os.replace(part, p)
        return p
    return None


def scan(p):
    ds = Dataset(p)
    chl = np.ma.filled(np.array(ds.variables["chlor_a"][:], dtype="float32"), -999.0)
    times = ds.variables["time"][:]
    out = []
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
        pv = np.full(gh * gw, -1.0, dtype="float32")
        pv[valid] = np.nanpercentile(win[valid], 90, axis=1)
        stamp = datetime.datetime.fromtimestamp(float(times[i]), datetime.timezone.utc).strftime("%Y%m%d")
        out.append({"stamp": stamp, "max": round(float(pv.max()), 2),
                    "heavy": int((pv >= 20).sum()), "file": os.path.basename(p)})
    return out


if __name__ == "__main__":
    rows = []
    for y in YEARS:
        for m in MONTHS:
            p = ensure(y, m)
            if not p:
                print("miss", y, m, flush=True)
                continue
            try:
                rows.extend(scan(p))
                print("ok", y, m, flush=True)
            except Exception as e:
                print("fail", y, m, type(e).__name__, str(e)[:80], flush=True)
    heavy = [r for r in rows if r["heavy"] > 0]
    json.dump({"days": rows, "heavy": heavy}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("days", len(rows), "heavy_days", len(heavy), "->", OUT, flush=True)
    print("top", sorted(rows, key=lambda r: -r["max"])[:5], flush=True)
