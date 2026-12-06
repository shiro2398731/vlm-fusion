# -*- coding: utf-8 -*-
"""事件驱动水华 heavy 数据集：HAEDAT 事件 → 下载 4km 叶绿素 → 事件坐标切窗渲染。"""
import calendar
import datetime
import glob
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
from netCDF4 import Dataset

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\vlmdisaster"
OUT = os.path.join(ROOT, "datasets", "01_optical_vnir", "bloom_chla_events")
IMG = os.path.join(OUT, "images")
RAW4 = os.path.join(ROOT, "data", "raw", "01_optical_vnir", "chla_4km")
os.makedirs(IMG, exist_ok=True)
os.makedirs(RAW4, exist_ok=True)
EVENTS = r"C:\vlm-fusion\outputs\haedat_china.json"
BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisVHNSQchlaDaily.nc"
LAT = (15.0, 42.0)
LON = (105.0, 130.0)
WIN = 64
OUT_SIZE = 384
MIN_VALID = 0.3

spec = importlib.util.spec_from_file_location(
    "bloom_render", os.path.join(ROOT, "src", "preprocess", "chla_bloom_render_json.py"))
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)


def month_file(y, m):
    return os.path.join(RAW4, "chla4_%04d%02d.nc" % (y, m))


def ensure_month(y, m):
    p = month_file(y, m)
    if os.path.exists(p) and os.path.getsize(p) > 1_000_000:
        return p
    d2 = calendar.monthrange(y, m)[1]
    url = ("%s?chlor_a[(%04d-%02d-01):1:(%04d-%02d-%02d)][(0.0)]"
           "[(%s):1:(%s)][(%s):1:(%s)]" % (BASE, y, m, y, m, d2,
                                           LAT[0], LAT[1], LON[0], LON[1]))
    part = p + ".part"
    r = subprocess.run(["curl.exe", "-g", "-L", "--noproxy", "*", "--ssl-no-revoke",
                        "--max-time", "900", "-s", "-o", part, url], capture_output=True)
    if os.path.exists(part) and os.path.getsize(part) > 1_000_000:
        os.replace(part, p)
        return p
    return None


def day_index(times, stamp):
    for i, tv in enumerate(times):
        d = datetime.datetime.fromtimestamp(float(tv), datetime.timezone.utc).strftime("%Y%m%d")
        if d == stamp:
            return i
    return None


def best_window(arr, la, lo, lat, lon):
    r = int(np.argmin(np.abs(lat - la)))
    c = int(np.argmin(np.abs(lon - lo)))
    best = None
    for dr in range(-WIN, WIN + 1, 8):
        for dc in range(-WIN, WIN + 1, 8):
            r0, c0 = r + dr, c + dc
            if r0 < 0 or c0 < 0 or r0 + WIN > arr.shape[0] or c0 + WIN > arr.shape[1]:
                continue
            win = arr[r0:r0 + WIN, c0:c0 + WIN]
            if np.isfinite(win).mean() < MIN_VALID:
                continue
            v = float(np.nanpercentile(win, 90))
            if best is None or v > best[0]:
                best = (v, r0, c0, win)
    return best


def render_event(win, path, stamp, la, lo):
    bm.render(win, path, stamp, la, lo)
    # 注：bm.render 的脚注写的是 9km 产品，事件集改用 4km，重绘脚注
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from PIL import Image as PILImage
    fig = plt.figure(figsize=(4.2, 4.2), dpi=100)
    ax = fig.add_axes([0.04, 0.14, 0.80, 0.76])
    im = ax.imshow(win, cmap="YlGn", norm=LogNorm(vmin=0.01, vmax=100),
                   aspect="auto", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("%s  (%.1fN %.1fE)" % (stamp, la, lo), fontsize=8)
    cax = fig.add_axes([0.86, 0.14, 0.035, 0.76])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("chlorophyll a (mg/m3)", fontsize=6.5)
    fig.text(0.04, 0.075, "NOAA ERDDAP nesdisVHNSQchlaDaily, 4 km", fontsize=6)
    fig.text(0.04, 0.035, "event-attributed severe bloom; white = no data", fontsize=6, color="#666")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    PILImage.open(path).convert("RGB").resize((OUT_SIZE, OUT_SIZE), PILImage.BILINEAR).save(path)


def main():
    events = [e for e in json.load(open(EVENTS, encoding="utf-8"))
              if e["country"] == "CHINA" and str(e["date"])[:4].isdigit()
              and int(str(e["date"])[:4]) >= 2020]
    print("events", len(events), flush=True)
    records, skipped = [], []
    for e in events:
        ds = str(e["date"])
        start = ds[:10]
        end = ds[11:21] if len(ds) >= 21 else start
        try:
            d0 = datetime.date.fromisoformat(start)
        except ValueError:
            skipped.append({"event": e["id"], "why": "bad date", "date": ds})
            continue
        try:
            d1 = datetime.date.fromisoformat(end)
        except ValueError:
            d1 = d0
        days = [d0 + datetime.timedelta(days=i) for i in range(min((d1 - d0).days + 1, 5))]
        got = 0
        for day in days[:2]:
            p = ensure_month(day.year, day.month)
            if not p:
                continue
            try:
                ds_nc = Dataset(p)
                lat = np.array(ds_nc.variables["latitude"][:])
                lon = np.array(ds_nc.variables["longitude"][:])
                chl = np.ma.filled(np.array(ds_nc.variables["chlor_a"][:], dtype="float32"), -999.0)
                times = ds_nc.variables["time"][:]
                idx = day_index(times, day.strftime("%Y%m%d"))
                if idx is None:
                    continue
                arr = np.where((chl[idx, 0] < 0) | (chl[idx, 0] > 200), np.nan, chl[idx, 0])
                bw = best_window(arr, e["lat"], e["lon"], lat, lon)
                if bw is None:
                    continue
                v, r0, c0, win = bw
                stamp = day.strftime("%Y%m%d")
                name = "bloom_event_%s_%s_r%d_c%d.png" % (
                    e["id"].replace(":", "_").replace("/", "_"), stamp, r0, c0)
                path = os.path.join(IMG, name)
                la = float(lat[min(r0 + WIN // 2, len(lat) - 1)])
                lo = float(lon[min(c0 + WIN // 2, len(lon) - 1)])
                render_event(win, path, stamp, la, lo)
                ans = {"disaster_type": "bloom", "detected": True, "severity": "heavy",
                       "physical_quantity": "p90_chla", "p90_chla": round(v, 2),
                       "criterion": ("HAEDAT documented harmful algal bloom event near "
                                     "this location/date; window P90 chlorophyll-a %.1f mg/m3"
                                     % v)}
                records.append({"image": path, "label": "heavy", "stamp": stamp,
                                "p90_chla": round(v, 2), "event_id": e["id"],
                                "lat": e["lat"], "lon": e["lon"],
                                "conversations": [
                                    {"from": "human", "value": "<image>" + bm.PROMPT},
                                    {"from": "gpt", "value": json.dumps(ans, ensure_ascii=False)}]})
                got += 1
            finally:
                try:
                    ds_nc.close()
                except Exception:
                    pass
        print("%-28s days=%d rendered=%d" % (e["id"], len(days), got), flush=True)
        if got == 0:
            skipped.append({"event": e["id"], "why": "no valid 4km window", "date": ds,
                            "lat": e["lat"], "lon": e["lon"]})
    json.dump(records, open(os.path.join(OUT, "train_bloom_chla_events_json.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(skipped, open(os.path.join(OUT, "skipped.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("records", len(records), "skipped", len(skipped), "->", OUT, flush=True)


if __name__ == "__main__":
    main()
