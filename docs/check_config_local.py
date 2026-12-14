# -*- coding: utf-8 -*-
"""安全检查：只输出 config_local 各项是否为空/占位，不打印值。"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = r"C:\vlm-fusion\scripts\config_local.py"
s = open(p, encoding="utf-8").read()
for line in s.splitlines():
    t = line.strip()
    if "=" not in t or t.startswith("#") or t.startswith("def") or t.startswith("return"):
        continue
    k, v = t.split("=", 1)
    k = k.strip()
    if not k.isidentifier():
        continue
    v = v.strip()
    empty = (v in ("''", '""', "", "None"))
    placeholder = any(x in v.lower() for x in ["your", "xxx", "example", "placeholder", "changeme"])
    print(k, "empty" if empty else ("placeholder" if placeholder else "NONEMPTY"), "len", len(v))
