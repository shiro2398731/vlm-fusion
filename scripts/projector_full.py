# -*- coding: utf-8 -*-
"""projector 完全体原型：手动合并视觉特征 + CLIP 投影 token，走语言塔训练/生成。"""
import json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
TRAIN = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_json.json"
HOLD = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_hold_json_val.json"
OUT_PT = r"C:\vlm-fusion\outputs\projector_coral_full.pt"
K = 4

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
    lm = model.model.language_model
    clip = ClipExtractor(); clip.load()
    projector = torch.nn.Linear(512, K * H).to("cuda")
    opt = torch.optim.AdamW(projector.parameters(), lr=1e-3)

    def vec_of(img):
        inp = clip.proc(images=Image.open(img).convert("RGB"), return_tensors="pt")
        inp = {k: v.to(clip.device) for k, v in inp.items()}
        with torch.no_grad():
            f = clip.model.get_image_features(pixel_values=inp["pixel_values"])
        return f.pooler_output[0].detach().float().to("cuda")

    def build(img_path, prompt, answer=None, gen=False):
        content = [{"type": "image"},
                   {"type": "text", "text": prompt + (("\n" + answer) if answer else "")}]
        text = proc.apply_chat_template([{"role": "user", "content": content}],
                                        tokenize=False, add_generation_prompt=gen)
        p = proc(text=[text], images=[Image.open(img_path).convert("RGB")], return_tensors="pt")
        p = {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}
        ids = p["input_ids"]
        with torch.no_grad():
            emb = embed(ids)
            io = model.model.get_image_features(p["pixel_values"], p["image_grid_thw"], return_dict=True)
            ie = torch.cat(io.pooler_output, dim=0).to(emb.device, emb.dtype)
            mask = (ids == img_tok).unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, ie)
        return p, emb, ids

    rows = [r for r in json.load(open(TRAIN, encoding="utf-8"))
            if os.path.exists(r.get("image", ""))][:60]
    for step, r in enumerate(rows):
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        answer = r["conversations"][1]["value"]
        v = vec_of(r["image"])
        p, emb, ids = build(r["image"], prompt, answer)
        soft = projector(v).view(1, K, H).to(torch.bfloat16)
        inputs_embeds = torch.cat([soft, emb], dim=1)
        attn = torch.ones(1, K + emb.shape[1], dtype=torch.long, device=0)
        labels = torch.full((1, K + emb.shape[1]), -100, dtype=torch.long, device=0)
        ans_ids = ids[0].tolist()
        n_ans = len(tok(answer, add_special_tokens=False).input_ids)
        labels[0, K + emb.shape[1] - n_ans:] = ids[0, -n_ans:]
        out = model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=labels)
        out.loss.backward(); opt.step(); opt.zero_grad()
        if step % 3 == 0:
            print("step %d loss %.3f" % (step, float(out.loss)), flush=True)
    torch.save(projector.state_dict(), OUT_PT)
    print("saved", OUT_PT)

    hold = [r for r in json.load(open(HOLD, encoding="utf-8"))
            if os.path.exists(r.get("image", ""))][:8]
    ok = 0
    for r in hold:
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        v = vec_of(r["image"])
        p, emb, ids = build(r["image"], prompt, gen=True)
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
        print("truth %-8s pred %-8s %s" % (r.get("label"), pred, txt[:70]), flush=True)
    print("full projector hold sev %d/%d" % (ok, len(hold)))
except Exception as e:
    print("FULL PROJECTOR FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
