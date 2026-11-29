# -*- coding: utf-8 -*-
"""层内门控 cross-attention adapter：CLIP 特征进 Qwen3-VL 注意力，含消融。"""
import json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch
import torch.nn as nn

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
TRAIN = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_json.json"
HOLD = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_hold_json_val.json"
OUT_PT = r"C:\vlm-fusion\outputs\gate_adapter_coral.pt"
OUT_LOG = r"C:\vlm-fusion\outputs\gate_adapter_log.json"
K = 4
PER_CLASS = 80
EPOCHS = 2
LAYERS = [8, 16, 24]

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from features.extractors import ClipExtractor
    from PIL import Image

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=qc, torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    for p in model.parameters():
        p.requires_grad_(False)
    H = model.config.text_config.hidden_size
    img_tok = model.config.image_token_id
    embed = model.get_input_embeddings()
    clip = ClipExtractor(); clip.load()

    projector = nn.Linear(512, K * H).to("cuda")
    adapters = nn.ModuleDict()
    for li in LAYERS:
        ad = nn.Module()
        ad.attn = nn.MultiheadAttention(H, 8, batch_first=True)
        ad.gate = nn.Parameter(torch.zeros(1))
        adapters["l%d" % li] = ad
    adapters = adapters.to("cuda")
    state = {"feats": None, "enabled": True}

    def make_hook(li):
        def hook(module, inp, out):
            if not state["enabled"] or state["feats"] is None:
                return None
            h = out[0] if isinstance(out, tuple) else out
            ad = adapters["l%d" % li]
            hf = h.float(); ff = state["feats"].float()
            o, _ = ad.attn(hf, ff, ff, need_weights=False)
            h2 = h + (torch.sigmoid(ad.gate) * o).to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return hook

    hooks = [model.model.language_model.layers[li].register_forward_hook(make_hook(li))
             for li in LAYERS]

    params = list(projector.parameters())
    for ad in adapters.values():
        params += list(ad.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)

    def vec_of(img):
        inp = clip.proc(images=Image.open(img).convert("RGB"), return_tensors="pt")
        inp = {k: v.to(clip.device) for k, v in inp.items()}
        with torch.no_grad():
            f = clip.model.get_image_features(pixel_values=inp["pixel_values"])
        return f.pooler_output[0].detach().float().to("cuda")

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
            io = model.model.get_image_features(p["pixel_values"], p["image_grid_thw"], return_dict=True)
            ie = torch.cat(io.pooler_output, dim=0).to(emb.device, emb.dtype)
            mask = (ids == img_tok).unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, ie)
        mask_len = None
        if answer is not None:
            pt = proc(text=[tmpl], images=[Image.open(img_path).convert("RGB")], return_tensors="pt")
            mask_len = pt["input_ids"].shape[1]
        return emb, ids, mask_len

    rows = [r for r in json.load(open(TRAIN, encoding="utf-8")) if os.path.exists(r.get("image", ""))]
    by = {}
    for r in rows:
        by.setdefault(r.get("label"), []).append(r)
    picked = []
    for lab in sorted(by):
        picked += by[lab][:PER_CLASS]
    print("train", {k: min(len(v), PER_CLASS) for k, v in by.items()}, "total", len(picked), flush=True)

    log = []
    step = 0
    for ep in range(EPOCHS):
        for r in picked:
            prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
            answer = r["conversations"][1]["value"]
            v = vec_of(r["image"])
            state["feats"] = projector(v).view(1, K, H)
            emb, ids, mask_len = build(r["image"], prompt, answer)
            attn = torch.ones(1, emb.shape[1], dtype=torch.long, device=0)
            labels = torch.full((1, emb.shape[1]), -100, dtype=torch.long, device=0)
            labels[0, mask_len:] = ids[0, mask_len:]
            out = model(inputs_embeds=emb, attention_mask=attn, labels=labels)
            out.loss.backward(); opt.step(); opt.zero_grad()
            if step % 40 == 0:
                log.append({"step": step, "loss": float(out.loss),
                            "gates": [round(float(torch.sigmoid(a.gate)), 3) for a in adapters.values()]})
                print("step %d loss %.3f gates %s" % (
                    step, float(out.loss),
                    [round(float(torch.sigmoid(a.gate)), 3) for a in adapters.values()]), flush=True)
            step += 1
    torch.save({"projector": projector.state_dict(),
                "adapters": adapters.state_dict()}, OUT_PT)

    hold = [r for r in json.load(open(HOLD, encoding="utf-8")) if os.path.exists(r.get("image", ""))]
    hb = {}
    for r in hold:
        hb.setdefault(r.get("label"), []).append(r)
    hp = [r for lab in sorted(hb) for r in hb[lab][:2]]

    def evaluate(mode):
        ok = 0
        for r in hp:
            prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
            v = vec_of(r["image"])
            if mode == "real":
                fl = projector(v).view(1, K, H)
            elif mode == "random":
                fl = torch.randn(1, K, H, device="cuda") * 0.5
            else:
                fl = torch.zeros(1, K, H, device="cuda")
            state["feats"] = fl; state["enabled"] = (mode != "off")
            emb, ids, _ = build(r["image"], prompt)
            attn = torch.ones(1, emb.shape[1], dtype=torch.long, device=0)
            with torch.no_grad():
                gen = model.generate(inputs_embeds=emb, attention_mask=attn,
                                     max_new_tokens=260, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gen[0], skip_special_tokens=True)
            try:
                pred = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("severity")
            except Exception:
                pred = None
            ok += pred == r.get("label")
        state["enabled"] = True
        return ok

    res = {}
    for mode, label in (("real", "门控开+真实特征"), ("off", "门控关"),
                        ("random", "随机特征"), ("zero", "全零特征")):
        res[mode] = evaluate(mode)
        print("%-14s %d/%d" % (label, res[mode], len(hp)), flush=True)
    json.dump({"layers": LAYERS, "K": K, "per_class": PER_CLASS, "epochs": EPOCHS,
               "steps": step, "log": log, "hold_n": len(hp), "ablation": res},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT_PT)
except Exception as e:
    print("GATE ADAPTER FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
