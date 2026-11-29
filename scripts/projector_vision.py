# -*- coding: utf-8 -*-
"""projector 接图像像素：前缀占位 token + embedding hook 注入 CLIP 投影（v2）。"""
import json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
TRAIN = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_json.json"
HOLD = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_hold_json_val.json"
OUT_PT = r"C:\vlm-fusion\outputs\projector_coral_vision.pt"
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
    clip = ClipExtractor(); clip.load()
    projector = torch.nn.Linear(512, K * H).to("cuda")
    opt = torch.optim.AdamW(projector.parameters(), lr=1e-3)
    emb_mod = model.get_input_embeddings()
    placeholder = tok.pad_token_id or tok.eos_token_id
    state = {"soft": None}

    def hook(module, inp, out):
        if state["soft"] is not None:
            out[:, :K, :] = state["soft"]
        return out
    emb_mod.register_forward_hook(hook)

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
        img = Image.open(img_path).convert("RGB")
        p = proc(text=[text], images=[img], return_tensors="pt")
        p = {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}
        mask_len = None
        if answer is not None:
            c2 = [{"type": "image"}, {"type": "text", "text": prompt}]
            t2 = proc.apply_chat_template([{"role": "user", "content": c2}],
                                          tokenize=False, add_generation_prompt=False)
            pp = proc(text=[t2], images=[img], return_tensors="pt")
            mask_len = K + pp["input_ids"].shape[1]
        ids = p["input_ids"]
        pad = torch.full((1, K), placeholder, dtype=ids.dtype, device=0)
        p["input_ids"] = torch.cat([pad, ids], dim=1)
        p["attention_mask"] = torch.cat(
            [torch.ones(1, K, dtype=p["attention_mask"].dtype, device=0), p["attention_mask"]], 1)
        return p, mask_len

    rows = [r for r in json.load(open(TRAIN, encoding="utf-8"))
            if os.path.exists(r.get("image", ""))][:20]
    for step, r in enumerate(rows):
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        answer = r["conversations"][1]["value"]
        v = vec_of(r["image"])
        state["soft"] = projector(v).view(1, K, H).to(torch.bfloat16)
        p, mask_len = build(r["image"], prompt, answer)
        labels = p["input_ids"].clone()
        labels[:, :mask_len] = -100
        p["labels"] = labels
        out = model(**p)
        out.loss.backward(); opt.step(); opt.zero_grad()
        if step % 5 == 0:
            print("step %d loss %.3f" % (step, float(out.loss)), flush=True)
    torch.save(projector.state_dict(), OUT_PT)
    print("saved", OUT_PT)

    hold = [r for r in json.load(open(HOLD, encoding="utf-8"))
            if os.path.exists(r.get("image", ""))][:8]
    ok = 0
    for r in hold:
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        v = vec_of(r["image"])
        state["soft"] = projector(v).view(1, K, H).to(torch.bfloat16)
        p, _ = build(r["image"], prompt, gen=True)
        with torch.no_grad():
            out = model.generate(input_ids=p["input_ids"], attention_mask=p["attention_mask"],
                                 pixel_values=p.get("pixel_values"),
                                 image_grid_thw=p.get("image_grid_thw"),
                                 max_new_tokens=80, do_sample=False)
        txt = tok.decode(out[0][p["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            pred = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("severity")
        except Exception:
            pred = None
        ok += pred == r.get("label")
        print("truth %-8s pred %-8s %s" % (r.get("label"), pred, txt[:70]), flush=True)
    print("projector+vision hold sev %d/%d" % (ok, len(hold)))
except Exception as e:
    print("VISION PROJECTOR FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
