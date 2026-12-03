# -*- coding: utf-8 -*-
"""严重度 → 细粒度强度分数（0–100）。

等级映射按关键词，未知等级在标签集内均匀分布。
强度 = Σ p(label) × score(label)，连续值；band 为 20 分一档。
"""
import re

_KEY = [
    ("none", 0.0), ("no_disaster", 0.0), ("clear", 0.0), ("quiet", 0.0),
    ("normal", 5.0), ("dry", 20.0), ("low", 25.0),
    ("mild", 30.0), ("slight", 30.0), ("light", 30.0), ("minor", 30.0),
    ("moderate", 50.0), ("medium", 50.0), ("watch", 45.0), ("alert1", 55.0),
    ("heavy", 70.0), ("severe", 75.0), ("high", 70.0), ("strong", 70.0),
    ("alert2", 80.0), ("extreme", 90.0), ("very_severe", 95.0), ("alert3", 95.0),
]


def _score(label):
    s = str(label).lower()
    best = None
    for k, v in _KEY:
        if k in s:
            if best is None or len(k) > best[1]:
                best = (v, len(k))
    if best is not None:
        return best[0]
    return None


def scores(labels):
    """返回 {label: 0-100}，未知标签按已知标签的顺序插值/均分。"""
    out, unknown = {}, []
    for l in labels:
        v = _score(l)
        if v is None:
            unknown.append(l)
        else:
            out[l] = v
    if unknown:
        known = sorted(out.values())
        if known:
            lo, hi = min(known), max(known)
        else:
            lo, hi = 10.0, 90.0
        for i, l in enumerate(unknown):
            out[l] = lo + (hi - lo) * (i + 1) / (len(unknown) + 1)
    return out


def expected(pairs):
    """pairs: [(label, prob), ...] → (强度 0-100, band)。"""
    sc = scores([l for l, _ in pairs])
    x = sum(float(p) * sc.get(l, 50.0) for l, p in pairs)
    x = max(0.0, min(100.0, x))
    return round(x, 1), band(x)


def band(x):
    b = int(x // 20)
    names = ["0-20", "20-40", "40-60", "60-80", "80-100"]
    return names[min(b, 4)]
