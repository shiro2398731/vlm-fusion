# -*- coding: utf-8 -*-
"""projector 扩展：40 样本训练、保存权重、在 hold 图上生成判读对比。"""
import json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
TRAIN = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_json.json"
HOLD = r"C:\vlmdisaster\LLaMA-Factory\data\train_coral_dhw_hold_json_val.json"
OUT_PT = r"C:\vlm-fusion\outputs\projector_coral.pt"
K = 4

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from features.extractors import ClipExtractor
    from PIL import Image
    import joblib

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
    emb_layer = model.get_input_embeddings()

    def vec_of(img):
        inp = clip.proc(images=Image.open(img).convert("RGB"), return_tensors="pt")
        inp = {k: v.to(clip.device) for k, v in inp.items()}
        with torch.no_grad():
            f = clip.model.get_image_features(pixel_values=inp["pixel_values"])
        return f.pooler_output[0].detach().float().to("cuda")

    rows = [r for r in json.load(open(TRAIN, encoding="utf-8"))
            if os.path.exists(r.get("image", ""))][:40]
    for step, r in enumerate(rows):
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        answer = r["conversations"][1]["value"]
        v = vec_of(r["image"])
        soft = projector(v).view(1, K, H).to(torch.bfloat16)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        a_ids = tok(answer, add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + a_ids], device=0)
        with torch.no_grad():
            emb = emb_layer(ids)
        inputs_embeds = torch.cat([soft, emb], dim=1)
        attn = torch.ones(1, K + ids.shape[1], dtype=torch.long, device=0)
        labels = ids.clone(); labels[:, :len(p_ids)] = -100
        labels = torch.cat([torch.full((1, K), -100, dtype=torch.long, device=0), labels], 1)
        loss = model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=labels).loss
        loss.backward(); opt.step(); opt.zero_grad()
        if step % 10 == 0:
            print("step %d loss %.3f" % (step, float(loss)), flush=True)
    torch.save(projector.state_dict(), OUT_PT)
    print("saved projector", OUT_PT)

    # 评估：文本提示 + soft tokens（不传图像像素）
    hold = [r for r in json.load(open(HOLD, encoding="utf-8"))
            if os.path.exists(r.get("image", ""))][:8]
    ok = 0
    for r in hold:
        prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
        v = vec_of(r["image"])
        soft = projector(v).view(1, K, H).to(torch.bfloat16)
        ids = torch.tensor([tok(prompt, add_special_tokens=False).input_ids], device=0)
        with torch.no_grad():
            emb = emb_layer(ids)
            out = model.generate(inputs_embeds=torch.cat([soft, emb], 1),
                                 attention_mask=torch.ones(1, K + ids.shape[1], dtype=torch.long, device=0),
                                 max_new_tokens=80, do_sample=False)
        txt = tok.decode(out[0], skip_special_tokens=True)
        try:
            pred = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("severity")
        except Exception:
            pred = None
        ok += pred == r.get("label")
        print("truth %-8s pred %-8s %s" % (r.get("label"), pred, txt[:60]), flush=True)
    print("projector hold sev %d/%d" % (ok, len(hold)))
except Exception as e:
    print("EXTENDED FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
