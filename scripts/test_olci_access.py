# -*- coding: utf-8 -*-
"""测试 Copernicus OLCI 产品目录与下载是否可以匿名访问。"""
import sys

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
flt = ("Collection/Name eq 'SENTINEL-3' and contains(Name,'OL_2_WFR') "
       "and ContentDate/Start gt 2023-08-01T00:00:00.000Z "
       "and ContentDate/Start lt 2023-08-02T00:00:00.000Z")
params = {"$filter": flt, "$top": "3", "$count": "true"}
try:
    r = requests.get(url, params=params, timeout=60)
    print("catalog", r.status_code, r.text[:400])
except Exception as e:
    print("catalog ERR", type(e).__name__, str(e)[:200])

# 试一个下载入口（无 token）
u = ("https://download.dataspace.copernicus.eu/odata/v1/Products("
     "00000000-0000-0000-0000-000000000000)/$value")
try:
    r = requests.get(u, timeout=30, allow_redirects=False)
    print("download-anon", r.status_code, r.headers.get("location", "")[:120])
except Exception as e:
    print("download ERR", type(e).__name__, str(e)[:150])
