# -*- coding: utf-8 -*-
"""已训练 projector 的均衡 hold 评估（2 张/类）。"""
import json, os, sys
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
HOLD = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_hold_json_val.json"
PT = r"C:\vlm-fusion\outputs\projector_coral_full.pt"
K = 4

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
projector.load_state_dict(torch.load(PT, map_location="cuda"))
projector.eval()

def vec_of(img):
    inp = clip.proc(images=Image.open(img).convert("RGB"), return_tensors="pt")
    inp = {k: v.to(clip.device) for k, v in inp.items()}
    with torch.no_grad():
        f = clip.model.get_image_features(pixel_values=inp["pixel_values"])
    return f.pooler_output[0].detach().float().to("cuda")

def build(img_path, prompt):
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    text = proc.apply_chat_template([{"role": "user", "content": content}],
                                    tokenize=False, add_generation_prompt=True)
    p = proc(text=[text], images=[Image.open(img_path).convert("RGB")], return_tensors="pt")
    p = {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}
    ids = p["input_ids"]
    with torch.no_grad():
        emb = embed(ids)
        io = model.model.get_image_features(p["pixel_values"], p["image_grid_thw"], return_dict=True)
        ie = torch.cat(io.pooler_output, dim=0).to(emb.device, emb.dtype)
        mask = (ids == img_tok).unsqueeze(-1).expand_as(emb)
        emb = emb.masked_scatter(mask, ie)
    return emb

rows = [r for r in json.load(open(HOLD, encoding="utf-8")) if os.path.exists(r.get("image", ""))]
by = {}
for r in rows:
    by.setdefault(r.get("label"), []).append(r)
picked = [r for lab in sorted(by) for r in by[lab][:2]]
print("labels", {k: len(v) for k, v in by.items()}, "picked", len(picked))
ok = 0
for r in picked:
    prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
    v = vec_of(r["image"])
    soft = projector(v).view(1, K, H).to(torch.bfloat16)
    emb = build(r["image"], prompt)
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
print("balanced hold sev %d/%d" % (ok, len(picked)))
