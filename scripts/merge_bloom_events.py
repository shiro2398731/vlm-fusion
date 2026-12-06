# -*- coding: utf-8 -*-
"""把事件 heavy 样本按事件切分后并入 bloom 训练集（可恢复）。"""
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
LF = r"C:\vlmdisaster\LLaMA-Factory\data"
TRAIN = os.path.join(LF, "train_bloom_chla_json.json")
BACKUP = os.path.join(LF, "train_bloom_chla_json.backup_before_events.json")
EV = r"C:\vlmdisaster\datasets\01_optical_vnir\bloom_chla_events\train_bloom_chla_events_json.json"
HOLD = r"C:\vlm-fusion\outputs\bloom_event_holdout.json"

events = json.load(open(EV, encoding="utf-8"))
ids = sorted({r["event_id"] for r in events})
hold_ids = set(ids[::5])          # 每 5 个事件取 1 个做 holdout
train_ev = [r for r in events if r["event_id"] not in hold_ids]
hold_ev = [r for r in events if r["event_id"] in hold_ids]
if not os.path.exists(BACKUP):
    shutil.copy(TRAIN, BACKUP)
rows = json.load(open(TRAIN, encoding="utf-8"))
have = {r.get("image") for r in rows}
added = 0
for r in train_ev:
    if r["image"] in have:
        continue
    rows.append(r)
    have.add(r["image"])
    added += 1
json.dump(rows, open(TRAIN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(hold_ev, open(HOLD, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("orig rows", len(rows) - added, "added", added, "holdout records", len(hold_ev),
      "holdout events", len(hold_ids), flush=True)
