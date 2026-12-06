# -*- coding: utf-8 -*-
"""扫描 ERDDAP 叶绿素日产品，找 P90>=20 的强水华日。"""
import datetime
import glob
import json
import os
import sys

import numpy as np
from netCDF4 import Dataset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RAW = r"C:\vlmdisaster\data\raw\01_optical_vnir\chla_erddap"
OUT = r"C:\vlm-fusion\outputs\heavy_days.json"
WIN = 64
STRIDE = 64
MIN_VALID = 0.5


def scan(f):
    ds = Dataset(f)
    chl = np.ma.filled(np.array(ds.variables["chlor_a"][:], dtype="float32"), -999.0)
    times = ds.variables["time"][:]
    lat = np.array(ds.variables["latitude"][:], dtype="float64")
    lon = np.array(ds.variables["longitude"][:], dtype="float64")
    out = []
    for i in range(chl.shape[0]):
        arr = np.where((chl[i, 0] < 0) | (chl[i, 0] > 200), np.nan, chl[i, 0])
        if arr.shape[0] < WIN or arr.shape[1] < WIN:
            continue
        win = np.lib.stride_tricks.sliding_window_view(arr, (WIN, WIN))[::STRIDE, ::STRIDE]
        win = win.reshape(win.shape[0] * win.shape[1], WIN * WIN)
        valid = np.isfinite(win).mean(1) >= MIN_VALID
        if not valid.any():
            continue
        p = np.nanpercentile(win[valid], 90, axis=1)
        stamp = datetime.datetime.fromtimestamp(float(times[i]), datetime.timezone.utc).strftime("%Y%m%d")
        mx = float(p.max())
        out.append({"stamp": stamp, "max_p90": round(mx, 1),
                    "heavy_windows": int((p >= 20).sum()),
                    "valid": int(valid.sum()), "file": os.path.basename(f)})
    return out


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(RAW, "chla_*.nc")))
    print("files", len(files), flush=True)
    rows = []
    for k, f in enumerate(files):
        try:
            rows.extend(scan(f))
        except Exception as e:
            print("FAIL", os.path.basename(f), type(e).__name__, str(e)[:120], flush=True)
        if k % 6 == 0:
            print("%d/%d" % (k, len(files)), flush=True)
    heavy = [r for r in rows if r["max_p90"] >= 20]
    json.dump({"days": rows, "heavy": heavy},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("days", len(rows), "heavy_days", len(heavy), "->", OUT, flush=True)
    print("top", sorted(heavy, key=lambda r: -r["max_p90"])[:10], flush=True)
