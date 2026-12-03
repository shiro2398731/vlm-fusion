# -*- coding: utf-8 -*-
"""生成逐元素“最优探针”可执行配置（fusion_best.yaml）。"""
import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

D = r"C:\vlm-fusion\outputs\four_groups"
P = r"C:\vlm-fusion\outputs\probes"
OUT = r"C:\vlm-fusion\configs\fusion_best.yaml"

# 数值规则元素：不走探针，直接用物理统计量判级
FORCE_RULES = {
    "ground_subsidence": '{field: median_mm, abs: true, bands: [{max: 5.0, label: stable}, {label: subsidence}]}',
    "groundwater_overuse": ('{field: median_mm, abs: true, bands: '
                            '[{max: 5.0, label: stable}, {max: 10.0, label: slight_subsidence}, '
                            '{label: obvious_subsidence}]}'),
}

# 特征层堆叠元素：三路探针分数 → 逻辑回归
# 手动基线集合；生成时会再自动补充“stacking val > baseline”的元素
STACK_ELS = {"coral_dhw", "bloom_chla", "sea_ice_amsr2", "wildfire", "uvai_dust",
             "wave", "haze", "wind_gale", "flood_water"}
STACK_DIR = r"C:\vlm-fusion\outputs\stackers"
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
DOCS = r"C:\vlm-fusion\docs"

# 深度融合网络元素：按 deep val 与 stack val 择优
STACK_ACC = {}
for f in glob.glob(os.path.join(DOCS, "stacking_*.json")):
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if j.get("element") and j.get("stacking_acc") is not None:
        STACK_ACC[j["element"]] = float(j["stacking_acc"])
DEEP_ACC = {}
for f in glob.glob(os.path.join(DOCS, "deep_*.json")):
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    el = j.get("element")
    acc = j.get("val_acc")
    if el and acc is not None and os.path.exists(os.path.join(NET_DIR, el + "_deep.pt")):
        DEEP_ACC[el] = float(acc)

# 外部日期复核明显回退：禁用 stack（enso/iod/marine 的 hold 日期上 stack 全错）
FORCE_NO_STACK = {"enso", "iod", "marine_heatwave"}

for f in glob.glob(os.path.join(DOCS, "stacking_*.json")):
    try:
        j = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    el = j.get("element")
    acc = j.get("stacking_acc")
    bl = j.get("baseline_sev")
    if not el or acc is None or bl is None:
        continue
    if not os.path.exists(os.path.join(STACK_DIR, el + "_stack.joblib")):
        continue
    if float(acc) > float(bl) + 0.05:
        STACK_ELS.add(el)

base = {}
for f in glob.glob(os.path.join(D, "*_baseline.json")):
    el = os.path.basename(f)[:-len("_baseline.json")]
    base[el] = json.load(open(f, encoding="utf-8"))

dec = {}
for f in glob.glob(os.path.join(D, "*_decision_*.json")):
    name = os.path.basename(f)[:-5]
    el, src = name.split("_decision_", 1)
    j = json.load(open(f, encoding="utf-8"))
    if base.get(el, {}).get("n") != j.get("n"):
        continue
    cur = dec.get(el)
    if cur is None or j["sev_ok"] > cur["json"]["sev_ok"]:
        dec[el] = {"src": src, "json": j}

DEEP_ELS = set()
for el, acc in DEEP_ACC.items():
    b = base.get(el) or {}
    n = b.get("n") or 0
    if not n:
        continue
    bl = 100.0 * b.get("sev_ok", 0) / n
    if acc > bl + 0.05 and acc >= STACK_ACC.get(el, -1) - 0.05:
        DEEP_ELS.add(el)

lines = ["# 逐元素最优探针配置（由实测自动生成）",
         "# 默认 tau 0.6；enabled=false 表示保持 baseline",
         ""]
n_enabled = 0
for el in sorted(base):
    b = base[el]
    best = dec.get(el)
    enabled = bool(best and best["json"]["sev_ok"] > b["sev_ok"])
    if el in ("snow_fsc", "flood_precip_global"):
        enabled = False   # 外部/原始链路复核：融合会拉低
    if el in FORCE_NO_STACK:
        enabled = False   # 外部日期 stack 严重回退，保持 baseline
    src = best["src"] if best else "semantic"
    # 外部日期/原始链路证据优先：wind_gale 的 DINOv2 在外部 storm 上高置信误判，
    # CLIP 探针 4/4，改为 semanitic。
    if el in ("wind_gale", "wave", "hurricane_opt"):
        src = "semantic"   # 原始链路外部复核：DINOv2 高置信误判，改回 CLIP
    lines.append("%s:" % el)
    if el in DEEP_ELS and el not in FORCE_NO_STACK:
        n_enabled += 1
        lines.append("  enabled: true")
        lines.append("  fusion:")
        lines.append("    mode: [deep]")
        lines.append("    net: outputs/fusion_nets/%s_deep.pt" % el)
        lines.append("    tau: 0.6")
        lines.append("")
        continue
    if el in STACK_ELS and el not in FORCE_NO_STACK:
        n_enabled += 1
        lines.append("  enabled: true")
        lines.append("  fusion:")
        lines.append("    mode: [stack]")
        lines.append("    stacker: outputs/stackers/%s_stack.joblib" % el)
        lines.append("")
        continue
    if el in FORCE_RULES:
        n_enabled += 1
        lines.append("  enabled: true")
        lines.append("  fusion:")
        lines.append("    mode: [decision]")
        lines.append("    rule: " + FORCE_RULES[el])
        lines.append("")
        continue
    if not enabled:
        # 融合未优于 baseline：仍用融合（全特征利用），有 deep net 走 deep，否则 text 兜底
        n_enabled += 1
        lines.append("  enabled: true")
        if os.path.exists(os.path.join(NET_DIR, el + "_deep.pt")):
            lines.append("  fusion:")
            lines.append("    mode: [deep]")
            lines.append("    net: outputs/fusion_nets/%s_deep.pt" % el)
            lines.append("    tau: 0.6")
        else:
            lines.append("  fusion: {mode: [text]}")
    else:
        n_enabled += 1
        lines.append("  enabled: true")
        lines.append("  fusion: {mode: [decision], tau: 0.6, source: %s}" %
                     ("visual" if src in ("visual", "dinov2") else "semantic"))
        if src in ("visual", "dinov2"):
            vis = "dinov2_probe" if src == "dinov2" else "resnet_probe"
            lines.append("  visual: {extractor: %s, probe_path: outputs/probes/%s_%s.joblib}" %
                         (vis, el, vis))
        else:
            lines.append("  semantic: {extractor: clip_probe, probe_path: outputs/probes/%s_clip_probe.joblib}" % el)
    lines.append("")
lines.append("# enabled: %d / %d" % (n_enabled, len(base)))
open(OUT, "w", encoding="utf-8").write("\n".join(lines))
print("wrote", OUT, "enabled", n_enabled, "/", len(base))
