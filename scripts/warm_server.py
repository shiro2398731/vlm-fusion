# -*- coding: utf-8 -*-
"""预热服务：触发一次 Qwen 加载，避免评测时与特征提取抢显存。"""
import sys

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
img = r"C:\vlmdisaster\datasets\06_radar_precipitation\flood\images_notitle\gpm_20260809_3024_1152.png"
try:
    with open(img, "rb") as f:
        r = requests.post("http://127.0.0.1:8078/api/predict",
                          data={"element": "gpm_nt", "fusion": "0"},
                          files={"file": ("x.png", f, "image/png")}, timeout=420)
    print("warm", r.status_code, flush=True)
except Exception as e:
    print("warm fail", type(e).__name__, str(e)[:150], flush=True)
