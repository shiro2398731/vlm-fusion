# -*- coding: utf-8 -*-
"""清单第2项：融合层向量 → token 注入 Qwen + LoRA 联合训练（多元素）。

阶段：A 逐元素用 DeepFusion 取 fused 向量（缓存）；B 多元素混合训练 LoRA+projector；
评估：均衡 hold，token 真实/全零/随机/无 token 四条件消融。
"""
import gc, json, os, random, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import torch.nn as nn

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
CACHE = r"C:\vlm-fusion\outputs\fused_vec_cache.json"
FT_CACHE = r"C:\vlm-fusion\outputs\fusion_text_cache.json"
OUT_DIR = os.environ.get("VLM_TOKEN_OUT", r"C:\vlm-fusion\outputs\lora_multi_element_token")
OUT_LOG = OUT_DIR + "_log.json"
K = 4
CAP = int(os.environ.get("CAP", "12"))
ELEMENTS = os.environ.get("VLM_ELEMENTS", "").split()

try:
    import yaml
    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)
    from fusion.net import DeepFusion

    if not ELEMENTS:
        cfg = yaml.safe_load(open(r"C:\vlm-fusion\configs\fusion_best.yaml", encoding="utf-8"))
        ELEMENTS = [el for el in cfg
                    if os.path.exists(os.path.join(r"C:\vlm-fusion\outputs\fusion_nets",
                                                   el + "_deep.pt"))]

    def rows_of(el, split, cap):
        p = os.path.join(VAL_DIR, "train_%s_json%s.json" % (el, split))
        if not os.path.exists(p):
            return []
        rows = json.load(open(p, encoding="utf-8"))
        rows = [r for r in rows
                if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
        seen = {}
        keep = []
        for r in rows:
            lab = r.get("label")
            if seen.get(lab, 0) >= cap:
                continue
            seen[lab] = seen.get(lab, 0) + 1
            keep.append(r)
        return keep

    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    ftc = json.load(open(FT_CACHE, encoding="utf-8")) if os.path.exists(FT_CACHE) else {}
    train_items = []
    eval_sets = {}
    for el in ELEMENTS:
        net_p = os.path.join(r"C:\vlm-fusion\outputs\fusion_nets", el + "_deep.pt")
        if not os.path.exists(net_p):
            continue
        ck = torch.load(net_p, map_location="cpu")
        labels = [str(x) for x in ck["labels"]]
        net = DeepFusion(ck["dims"], len(labels))
        net.load_state_dict(ck["state"]); net.eval()
        paths = ck.get("paths") or {}
        encs = {}
        for name, path in paths.items():
            if not path:
                continue
            if name == "clip":
                ex = ClipProbeExtractor(probe_path=path)
            elif name == "resnet":
                ex = ResNetProbeExtractor(probe_path=path)
            else:
                ex = DinoProbeExtractor(probe_path=path)
            ex.load()
            encs[name] = ex

        def fused(el, img):
            k = "%s|%s" % (el, img)
            if k in cache:
                return torch.tensor(cache[k], dtype=torch.float32)
            xs = []
            for name, ex in encs.items():
                b = ex.extract(FeatureBundle(element=el, image_path=img))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
            with torch.no_grad():
                _, f = net(xs)
            out = f[0].cpu().tolist()
            cache[k] = out
            return torch.tensor(out, dtype=torch.float32)

        tr = rows_of(el, "", CAP)
        for r in tr:
            r["_el"] = el
            r["_vec"] = fused(el, r.get("image") or r["images"][0])
        train_items += tr
        ev = rows_of(el, "_val", 2)
        for r in ev:
            r["_el"] = el
            r["_vec"] = fused(el, r.get("image") or r["images"][0])
        eval_sets[el] = ev
        json.dump(cache, open(CACHE, "w", encoding="utf-8"))
        print("%-16s train %d eval %d" % (el, len(tr), len(ev)), flush=True)
        del encs, net, ck
        gc.collect(); torch.cuda.empty_cache()

    random.shuffle(train_items)
    print("total train", len(train_items), flush=True)

    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=qc, torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                            bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    H = base.config.text_config.hidden_size
    img_tok = base.config.image_token_id
    embed = base.get_input_embeddings()
    proj = nn.Linear(256, K * H).to("cuda")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]
                            + list(proj.parameters()), lr=2e-4)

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

    log = []
    step = 0
    pad_id = tok.pad_token_id or 0

    def prefix_of(el, img, vec, mode="real"):
        ft = ftc.get("%s|%s" % (el, img), "")
        ids = tok(ft, add_special_tokens=False).input_ids[:K]
        while len(ids) < K:
            ids.append(pad_id)
        te = embed(torch.tensor([ids], device=0))
        if mode == "real":
            v = proj(vec.to("cuda")).view(1, K, H)
        elif mode == "zero":
            v = torch.zeros(1, K, H, device="cuda")
        elif mode == "random":
            v = (torch.randn(1, K, H, device="cuda") * 0.02).to(proj.weight.dtype)
        else:
            return te.to(torch.bfloat16)
        return (te + v).to(torch.bfloat16)

    for r in train_items:
        img = r.get("image") or r["images"][0]
        prompt = "[element: %s] " % r["_el"] + \
                 r["conversations"][0]["value"].replace("<image>", "").strip()
        answer = r["conversations"][1]["value"]
        emb, ids, ml = build(img, prompt, answer)
        soft = prefix_of(r["_el"], img, r["_vec"], "real")
        inputs = torch.cat([soft, emb], 1)
        attn = torch.ones(1, inputs.shape[1], dtype=torch.long, device=0)
        labels = torch.full((1, inputs.shape[1]), -100, dtype=torch.long, device=0)
        labels[0, K + ml:] = ids[0, ml:]
        out = model(inputs_embeds=inputs, attention_mask=attn, labels=labels)
        out.loss.backward(); opt.step(); opt.zero_grad()
        if step % 50 == 0:
            log.append({"step": step, "element": r["_el"], "loss": float(out.loss)})
            print("step %d %-16s loss %.3f" % (step, r["_el"], float(out.loss)), flush=True)
        step += 1
    model.save_pretrained(OUT_DIR)
    torch.save(proj.state_dict(), os.path.join(OUT_DIR, "proj.pt"))
    print("saved", OUT_DIR)

    def evaluate(el, mode):
        ok = 0
        for r in eval_sets[el]:
            img = r.get("image") or r["images"][0]
            prompt = "[element: %s] " % el + \
                     r["conversations"][0]["value"].replace("<image>", "").strip()
            emb, ids, _ = build(img, prompt)
            soft = prefix_of(el, img, r["_vec"], mode)
            inputs = emb if soft is None else torch.cat([soft, emb], 1)
            attn = torch.ones(1, inputs.shape[1], dtype=torch.long, device=0)
            with torch.no_grad():
                gen = model.generate(inputs_embeds=inputs, attention_mask=attn,
                                     max_new_tokens=100, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gen[0], skip_special_tokens=True)
            import re as _re
            m = _re.search(r'"severity"\s*:\s*"([^"]+)"', txt)
            pred = m.group(1) if m else None
            ok += pred == r.get("label")
        return ok

    res = {}
    for el in eval_sets:
        if not eval_sets[el]:
            continue
        row = {m: evaluate(el, m) for m in ("real", "zero", "random", "none")}
        row["n"] = len(eval_sets[el])
        res[el] = row
        print("%-16s real %d zero %d random %d none %d / %d" % (
            el, row["real"], row["zero"], row["random"], row["none"], row["n"]), flush=True)
    json.dump({"train_n": len(train_items), "steps": step, "log": log, "eval": res},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done")
except Exception as e:
    print("TOKEN MULTI FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
