# -*- coding: utf-8 -*-
"""把前端面向用户的“元素”替换为遥感术语“灾种”。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

p = r"C:\vlm-fusion\web\index.html"
s = open(p, encoding="utf-8").read()
pairs = [
    ("每栏元素可一键", "每类灾种可一键"),
    ("选择元素（当前采集方式）", "选择灾种（当前采集方式）"),
    ("搜索元素（中英文均可）", "搜索灾种（中英文均可）"),
    ("汇总研判（已跑的元素）", "汇总研判（已跑的灾种）"),
    ("左侧选一个元素", "左侧选一个灾种"),
    ("先在左边选一个元素", "先在左边选一个灾种"),
    ("请手动选元素", "请手动选灾种"),
    ("先选元素", "先选灾种"),
    ("这个元素没有样例图", "这个灾种没有样例图"),
    ("元素 <b>", "灾种 <b>"),
    ("先跑至少一个元素", "先跑至少一个灾种"),
    ("个元素）", "个灾种）"),
    ("参与元素", "参与灾种"),
    ("当前元素", "当前灾种"),
    ("按元素", "按灾种"),
]
for a, b in pairs:
    s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s)
print("replaced; remaining 元素 count:", s.count("元素"))
