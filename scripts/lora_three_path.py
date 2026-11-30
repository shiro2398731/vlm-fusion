# -*- coding: utf-8 -*-
"""三路条件 LoRA 完全体：image + CLIP 特征偏置 + LoRA 微调，coral 训练/均衡 hold。"""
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
OUT_DIR = r"C:\vlm-fusion\outputs\lora_three_path_coral"
OUT_LOG = r"C:\vlm-fusion\outputs\lora_three_path_log.json"
SUFFIX = os.environ.get("SUFFIX", "")
if SUFFIX:
    OUT_DIR += "_" + SUFFIX
    OUT_LOG = OUT_LOG[:-5] + "_" + SUFFIX + ".json"
K = 4
PER_CLASS = 80
EPOCHS = 2
LR = 2e-4
USE_FEAT_TRAIN = os.environ.get("FEAT", "1") == "1"

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    from features.extractors import ClipExtractor
    from PIL import Image

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=qc, torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)
    model.print_trainable_parameters()
    H = base.config.text_config.hidden_size
    img_tok = base.config.image_token_id
    embed = base.get_input_embeddings()
    clip = ClipExtractor(); clip.load()
    proj = nn.Linear(512, H).to("cuda")
    gate = nn.Parameter(torch.zeros(1, device="cuda"))
    params = [p for p in model.parameters() if p.requires_grad] + list(proj.parameters()) + [gate]
    opt = torch.optim.AdamW(params, lr=LR)

    def vec_of(img):
        inp = clip.proc(images=Image.open(img).convert("RGB"), return_tensors="pt")
        inp = {k: v.to(clip.device) for k, v in inp.items()}
        with torch.no_grad():
            f = clip.model.get_image_features(pixel_values=inp["pixel_values"])
        return f.pooler_output[0].detach().float().to("cuda")

    def build(img_path, prompt, answer=None, use_feat=True):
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
        if use_feat:
            bias = torch.sigmoid(gate) * proj(vec_of(img_path)).view(1, H)
            ie = ie + bias.to(ie.dtype)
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
    print("train", len(picked), "FEAT", USE_FEAT_TRAIN, flush=True)

    log = []
    step = 0
    for ep in range(EPOCHS):
        for r in picked:
            prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
            answer = r["conversations"][1]["value"]
            emb, ids, mask_len = build(r["image"], prompt, answer, use_feat=USE_FEAT_TRAIN)
            attn = torch.ones(1, emb.shape[1], dtype=torch.long, device=0)
            labels = torch.full((1, emb.shape[1]), -100, dtype=torch.long, device=0)
            labels[0, mask_len:] = ids[0, mask_len:]
            out = model(inputs_embeds=emb, attention_mask=attn, labels=labels)
            out.loss.backward(); opt.step(); opt.zero_grad()
            if step % 40 == 0:
                log.append({"step": step, "loss": float(out.loss),
                            "gate": float(torch.sigmoid(gate))})
                print("step %d loss %.3f gate %.3f" % (step, float(out.loss),
                                                       float(torch.sigmoid(gate))), flush=True)
            step += 1
    model.save_pretrained(OUT_DIR)
    torch.save({"proj": proj.state_dict(), "gate": gate.detach()},
               os.path.join(OUT_DIR, "feature_proj.pt"))

    hold = [r for r in json.load(open(HOLD, encoding="utf-8")) if os.path.exists(r.get("image", ""))]
    hb = {}
    for r in hold:
        hb.setdefault(r.get("label"), []).append(r)
    hp = [r for lab in sorted(hb) for r in hb[lab][:2]]
    print("hold", len(hp), flush=True)

    def evaluate(use_feat):
        ok = 0
        for r in hp:
            prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
            emb, ids, _ = build(r["image"], prompt, use_feat=use_feat)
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
        return ok

    res = {"feat_on": evaluate(True), "feat_off": evaluate(False)}
    for k, v in res.items():
        print("%-10s %d/%d" % (k, v, len(hp)), flush=True)
    json.dump({"FEAT_TRAIN": USE_FEAT_TRAIN, "steps": step, "log": log,
               "hold_n": len(hp), "ablation": res},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT_DIR)
except Exception as e:
    print("LORA THREE PATH FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
