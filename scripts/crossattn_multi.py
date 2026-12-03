# -*- coding: utf-8 -*-
"""跨层注入实验：融合向量经 cross-attention 注入 Qwen 中间层 + LoRA。

消融：real（融合向量）/ zero（全零）/ none（不注入）。
输出：outputs/lora_multi_element_crossattn + crossattn.pt + log json。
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
OUT_DIR = os.environ.get("VLM_CROSS_OUT", r"C:\vlm-fusion\outputs\lora_multi_element_crossattn")
OUT_LOG = OUT_DIR + "_log.json"
ELEMENTS = os.environ.get("VLM_ELEMENTS", "coral_dhw sea_ice_amsr2 uvai_dust haze wind_gale").split()
CAP = int(os.environ.get("CAP", "12"))
LAYER = int(os.environ.get("LAYER", "18"))

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    vecs = json.load(open(VEC, encoding="utf-8"))
    import numpy as np
    import yaml

    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)
    from fusion.net import DeepFusion

    def build_vecs(el, imgs):
        """补算缺失的融合向量：三路嵌入 → DeepFusion fused。"""
        net_p = os.path.join(r"C:\vlm-fusion\outputs\fusion_nets", el + "_deep.pt")
        if not os.path.exists(net_p):
            return
        ck = torch.load(net_p, map_location="cpu")
        labels = [str(x) for x in ck["labels"]]
        net = DeepFusion(ck["dims"], len(labels))
        net.load_state_dict(ck["state"]); net.eval()
        encs = {}
        for name, path in (ck.get("paths") or {}).items():
            if not path:
                continue
            if name == "clip":
                ex = ClipProbeExtractor(probe_path=path)
            elif name == "resnet":
                ex = ResNetProbeExtractor(probe_path=path)
            else:
                ex = DinoProbeExtractor(probe_path=path)
            ex.load(); encs[name] = ex
        for img in imgs:
            k = "%s|%s" % (el, img)
            if k in vecs:
                continue
            xs = []
            for name, ex in encs.items():
                b = ex.extract(FeatureBundle(element=el, image_path=img))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
            with torch.no_grad():
                _, f = net(xs)
            vecs[k] = f[0].cpu().tolist()
        json.dump(vecs, open(VEC, "w", encoding="utf-8"))
        print("vecs built for", el, len(imgs), flush=True)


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
        imgs = [r.get("image") or r["images"][0] for r in rows_of(el, CAP)]
        imgs += [r.get("image") or r["images"][0] for r in rows_of(el, 2)]
        build_vecs(el, imgs)
    for el in ELEMENTS:
        tr = rows_of(el, CAP)
        for r in tr:
            r["_el"] = el
            r["_img"] = r.get("image") or r["images"][0]
            r["_vec"] = vecs.get("%s|%s" % (el, r["_img"]))
            if r["_vec"] is not None:
                train_items.append(r)
        ev = rows_of(el, 2)
        for r in ev:
            r["_el"] = el
            r["_img"] = r.get("image") or r["images"][0]
            r["_vec"] = vecs.get("%s|%s" % (el, r["_img"]))
        eval_sets[el] = [r for r in ev if r["_vec"] is not None]
    print("train", len(train_items), "elements", {k: len(v) for k, v in eval_sets.items()}, flush=True)

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=qc, torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                            bias="none", task_type="CAUSAL_LM"))
    H = base.config.text_config.hidden_size
    img_tok = base.config.image_token_id
    embed = base.get_input_embeddings()

    # 找 36 层的 decoder layer 列表
    layers = None
    for name, mod in base.named_modules():
        if name.endswith(".layers") and len(list(mod.children())) == 36:
            layers = list(mod.children())
            break
    assert layers, "decoder layers not found"
    target = layers[LAYER]
    attn = nn.MultiheadAttention(H, 8, kdim=256, vdim=256, batch_first=True).to("cuda").to(torch.bfloat16)
    gate = nn.Parameter(torch.zeros(1, device="cuda"))
    holder = {"vec": None}

    def hook(mod, inp, out):
        if holder["vec"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        kv = holder["vec"].reshape(1, 1, 256).to(h.dtype)
        a, _ = attn(h, kv, kv, need_weights=False)
        h2 = h + gate.to(h.dtype) * a.to(h.dtype)
        return (h2,) + out[1:] if isinstance(out, tuple) else h2

    handle = target.register_forward_hook(hook)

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

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]
                            + list(attn.parameters()) + [gate], lr=1e-4)
    log, step = [], 0
    for r in train_items:
        prompt = "[element: %s] " % r["_el"] + \
                 r["conversations"][0]["value"].replace("<image>", "").strip()
        answer = r["conversations"][1]["value"]
        emb, ids, ml = build(r["_img"], prompt, answer)
        attn_par = attn.parameters()
        for q in attn_par:
            q.requires_grad_(True)
        holder["vec"] = torch.tensor(r["_vec"], dtype=torch.float32, device="cuda")
        labels = torch.full((1, emb.shape[1]), -100, dtype=torch.long, device=0)
        labels[0, ml:] = ids[0, ml:]
        out = model(inputs_embeds=emb, labels=labels)
        out.loss.backward(); opt.step(); opt.zero_grad()
        holder["vec"] = None
        if step % 50 == 0:
            log.append({"step": step, "el": r["_el"], "loss": float(out.loss)})
            print("step %d %-14s loss %.3f" % (step, r["_el"], float(out.loss)), flush=True)
        step += 1
    model.save_pretrained(OUT_DIR)
    torch.save({"attn": attn.state_dict(), "gate": gate.detach().cpu()}, os.path.join(OUT_DIR, "crossattn.pt"))
    print("saved", OUT_DIR)

    def evaluate(el, mode):
        ok = 0
        for r in eval_sets[el]:
            prompt = "[element: %s] " % el + \
                     r["conversations"][0]["value"].replace("<image>", "").strip()
            emb, ids, _ = build(r["_img"], prompt)
            if mode == "real":
                holder["vec"] = torch.tensor(r["_vec"], dtype=torch.float32, device="cuda")
            elif mode == "zero":
                holder["vec"] = torch.zeros(256, dtype=torch.float32, device="cuda")
            else:
                holder["vec"] = None
            with torch.no_grad():
                gen = model.generate(inputs_embeds=emb, max_new_tokens=100, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            holder["vec"] = None
            txt = tok.decode(gen[0], skip_special_tokens=True)
            m = re.search(r'"severity"\s*:\s*"([^"]+)"', txt)
            ok += (m.group(1) if m else None) == r.get("label")
        return ok

    res = {}
    for el in eval_sets:
        res[el] = {"n": len(eval_sets[el]),
                   "real": evaluate(el, "real"),
                   "zero": evaluate(el, "zero"),
                   "none": evaluate(el, "none")}
        print("%-16s real %d zero %d none %d / %d" % (
            el, res[el]["real"], res[el]["zero"], res[el]["none"], res[el]["n"]), flush=True)
    json.dump({"steps": step, "log": log, "eval": res,
               "layer": LAYER, "gate": float(gate)},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done")
except Exception as e:
    print("CROSSATTN FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
