# -*- coding: utf-8 -*-
"""完全体 projector v3：标准 assistant 头 SFT，类别均衡，保存+均衡 hold 评估。"""
import json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
TRAIN = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_json.json"
HOLD = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_hold_json_val.json"
OUT_PT = r"C:\vlm-fusion\outputs\projector_coral_full3.pt"
OUT_LOG = r"C:\vlm-fusion\outputs\projector_full3_log.json"
K = 4
PER_CLASS = 80
EPOCHS = 2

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
    projector = torch.nn.Linear(512, K * H).to("cuda")
    opt = torch.optim.AdamW(projector.parameters(), lr=1e-3)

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
            mask_len = K + pt["input_ids"].shape[1]
        return p, emb, ids, mask_len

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
            p, emb, ids, mask_len = build(r["image"], prompt, answer)
            soft = projector(v).view(1, K, H).to(torch.bfloat16)
            inputs_embeds = torch.cat([soft, emb], dim=1)
            attn = torch.ones(1, K + emb.shape[1], dtype=torch.long, device=0)
            labels = torch.full((1, K + emb.shape[1]), -100, dtype=torch.long, device=0)
            labels[0, mask_len:] = ids[0, mask_len - K:]
            out = model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=labels)
            out.loss.backward(); opt.step(); opt.zero_grad()
            if step % 40 == 0:
                log.append({"step": step, "loss": float(out.loss)})
                print("epoch %d step %d loss %.3f" % (ep, step, float(out.loss)), flush=True)
            step += 1
    torch.save(projector.state_dict(), OUT_PT)

    hold = [r for r in json.load(open(HOLD, encoding="utf-8")) if os.path.exists(r.get("image", ""))]
    hb = {}
    for r in hold:
        hb.setdefault(r.get("label"), []).append(r)
    hp = [r for lab in sorted(hb) for r in hb[lab][:2]]
    ok = 0
    for r in hp:
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        v = vec_of(r["image"])
        p, emb, ids, _ = build(r["image"], prompt)
        soft = projector(v).view(1, K, H).to(torch.bfloat16)
        inputs_embeds = torch.cat([soft, emb], dim=1)
        attn = torch.ones(1, K + emb.shape[1], dtype=torch.long, device=0)
        with torch.no_grad():
            gen = model.generate(inputs_embeds=inputs_embeds, attention_mask=attn,
                                 max_new_tokens=80, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        txt = tok.decode(gen[0], skip_special_tokens=True)
        try:
            pred = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("severity")
        except Exception:
            pred = None
        ok += pred == r.get("label")
        print("truth %-8s pred %-8s %s" % (r.get("label"), pred, txt[:60]), flush=True)
    print("balanced hold sev %d/%d" % (ok, len(hp)))
    json.dump({"per_class": PER_CLASS, "epochs": EPOCHS, "steps": step,
               "log": log, "hold_ok": ok, "hold_n": len(hp)},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT_PT)
except Exception as e:
    print("FULL3 FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
