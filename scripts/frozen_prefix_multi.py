# -*- coding: utf-8 -*-
"""冻结大模型、只训练软前缀（K=16）+ 线性投影的实验。

对比：real（融合向量）/ zero（全零）/ none（不加前缀）。
输出：outputs/lora_multi_element_frozenprefix + log json。
"""
import json
import os
import re
import sys
import traceback

sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch
import torch.nn as nn

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
VEC = r"C:\vlm-fusion\outputs\fused_vec_cache.json"
OUT_DIR = r"C:\vlm-fusion\outputs\lora_multi_element_frozenprefix"
OUT_LOG = OUT_DIR + "_log.json"
ELEMENTS = os.environ.get("VLM_ELEMENTS", "coral_dhw sea_ice_amsr2 uvai_dust haze wind_gale").split()
CAP = int(os.environ.get("CAP", "12"))
K = int(os.environ.get("K", "16"))

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from PIL import Image

    vecs = json.load(open(VEC, encoding="utf-8"))

    def rows_of(el, cap):
        p = os.path.join(VAL_DIR, "train_%s_json_val.json" % el)
        rows = [r for r in json.load(open(p, encoding="utf-8"))
                if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
        by = {}
        for r in rows:
            by.setdefault(r.get("label"), []).append(r)
        out = []
        for lab in sorted(by):
            out += by[lab][:cap]
        return out

    train_items, eval_sets = [], {}
    for el in ELEMENTS:
        for cap, dst in ((CAP, "tr"), (2, "ev")):
            for r in rows_of(el, cap):
                img = r.get("image") or r["images"][0]
                r["_el"] = el; r["_img"] = img
                r["_vec"] = vecs.get("%s|%s" % (el, img))
                if r["_vec"] is not None:
                    (train_items if dst == "tr" else eval_sets.setdefault(el, [])).append(r)
    print("train", len(train_items), flush=True)

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=qc, torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    for p in base.parameters():
        p.requires_grad_(False)
    base.eval()
    H = base.config.text_config.hidden_size
    img_tok = base.config.image_token_id
    embed = base.get_input_embeddings()
    proj = nn.Linear(256, K * H).to("cuda").to(torch.bfloat16)
    opt = torch.optim.AdamW(proj.parameters(), lr=1e-3)

    def build(img_path, prompt, answer=None):
        tmpl = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        text = tmpl + (answer or "")
        p = proc(text=[text], images=[Image.open(img_path).convert("RGB")], return_tensors="pt")
        p = {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}
        ids = p["input_ids"]
        with torch.no_grad():
            emb = embed(ids)
            io = base.model.get_image_features(p["pixel_values"], p["image_grid_thw"], return_dict=True)
            ie = torch.cat(io.pooler_output, dim=0).to(emb.device, emb.dtype)
            mask = (ids == img_tok).unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, ie)
        ml = None
        if answer is not None:
            pt = proc(text=[tmpl], images=[Image.open(img_path).convert("RGB")], return_tensors="pt")
            ml = pt["input_ids"].shape[1]
        return emb, ids, ml

    log, step = [], 0
    for r in train_items:
        prompt = "[element: %s] " % r["_el"] + \
                 r["conversations"][0]["value"].replace("<image>", "").strip()
        answer = r["conversations"][1]["value"]
        emb, ids, ml = build(r["_img"], prompt, answer)
        soft = proj(torch.tensor([r["_vec"]], device="cuda", dtype=torch.float32).to(torch.bfloat16)) \
            .view(1, K, H).to(torch.bfloat16)
        inputs = torch.cat([soft, emb], 1)
        labels = torch.full((1, inputs.shape[1]), -100, dtype=torch.long, device=0)
        labels[0, K + ml:] = ids[0, ml:]
        out = base(inputs_embeds=inputs, labels=labels)
        out.loss.backward(); opt.step(); opt.zero_grad()
        if step % 50 == 0:
            log.append({"step": step, "el": r["_el"], "loss": float(out.loss)})
            print("step %d %-14s loss %.3f" % (step, r["_el"], float(out.loss)), flush=True)
        step += 1
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(proj.state_dict(), os.path.join(OUT_DIR, "proj.pt"))
    print("saved", OUT_DIR)

    def evaluate(el, mode):
        ok = 0
        for r in eval_sets.get(el, []):
            prompt = "[element: %s] " % el + \
                     r["conversations"][0]["value"].replace("<image>", "").strip()
            emb, ids, _ = build(r["_img"], prompt)
            if mode == "none":
                inputs = emb
            else:
                v = r["_vec"] if mode == "real" else [0.0] * 256
                soft = proj(torch.tensor([v], device="cuda", dtype=torch.float32).to(torch.bfloat16)) \
                    .view(1, K, H).to(torch.bfloat16)
                inputs = torch.cat([soft, emb], 1)
            with torch.no_grad():
                gen = base.generate(inputs_embeds=inputs, max_new_tokens=100, do_sample=False,
                                    eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gen[0], skip_special_tokens=True)
            m = re.search(r'"severity"\s*:\s*"([^"]+)"', txt)
            ok += (m.group(1) if m else None) == r.get("label")
        return ok

    res = {}
    for el in eval_sets:
        res[el] = {"n": len(eval_sets[el]), "real": evaluate(el, "real"),
                   "zero": evaluate(el, "zero"), "none": evaluate(el, "none")}
        print("%-16s real %d zero %d none %d / %d" % (
            el, res[el]["real"], res[el]["zero"], res[el]["none"], res[el]["n"]), flush=True)
    json.dump({"steps": step, "log": log, "eval": res, "K": K},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done")
except Exception as e:
    print("FROZENPREFIX FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
