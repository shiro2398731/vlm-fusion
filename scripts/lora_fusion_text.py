# -*- coding: utf-8 -*-
"""P1：融合分数条件 LoRA（图 + 深度融合分数文本 → LoRA 训练）。"""
import json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
NET = r"C:\vlm-fusion\outputs\fusion_nets\coral_dhw_deep.pt"
OUT_DIR = r"C:\vlm-fusion\outputs\lora_fusion_text_coral"
OUT_LOG = r"C:\vlm-fusion\outputs\lora_fusion_text_log.json"
EL = "coral_dhw"
PER_CLASS = 80
EPOCHS = 2
LR = 2e-4

try:
    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)
    from fusion.net import DeepFusion

    ck = torch.load(NET, map_location="cpu")
    labels = [str(x) for x in ck["labels"]]
    net = DeepFusion(ck["dims"], len(labels))
    net.load_state_dict(ck["state"]); net.eval()
    encs = {
        "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, EL + "_clip_probe.joblib")),
        "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, EL + "_resnet_probe.joblib")),
        "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, EL + "_dinov2_probe.joblib")),
    }
    for e in encs.values():
        e.load()

    def fusion_text(img):
        xs = []
        for name, ex in encs.items():
            b = ex.extract(FeatureBundle(element=EL, image_path=img))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
        with torch.no_grad():
            probs = net.predict_proba(xs)[0].tolist()
        pairs = sorted(zip(labels, probs), key=lambda p: -p[1])
        return "Fusion scores: " + ", ".join("%s=%.3f" % p for p in pairs)

    def load_rows(split):
        p = os.path.join(VAL_DIR, "train_%s_json%s.json" % (EL, split))
        rows = json.load(open(p, encoding="utf-8"))
        rows = [r for r in rows
                if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
        cap = {}
        keep = []
        for r in rows:
            lab = r.get("label")
            if cap.get(lab, 0) >= PER_CLASS:
                continue
            cap[lab] = cap.get(lab, 0) + 1
            keep.append(r)
        return keep

    tr = load_rows("")
    ho = load_rows("_val")
    for r in tr:
        r["_ft"] = fusion_text(r.get("image") or r["images"][0])
    for r in ho:
        r["_ft"] = fusion_text(r.get("image") or r["images"][0])
    print("fusion text ready", len(tr), len(ho), flush=True)
    del encs, net, ck
    torch.cuda.empty_cache()

    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model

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
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    def build(img, prompt, answer=None):
        from PIL import Image
        tmpl = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False, add_generation_prompt=True)
        text = tmpl + (answer or "")
        p = proc(text=[text], images=[Image.open(img).convert("RGB")],
                 return_tensors="pt")
        p = {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}
        mask_len = None
        if answer is not None:
            pt = proc(text=[tmpl],
                      images=[Image.open(img).convert("RGB")],
                      return_tensors="pt")
            mask_len = pt["input_ids"].shape[1]
        return p, mask_len

    log = []
    step = 0
    for ep in range(EPOCHS):
        for r in tr:
            img = r.get("image") or r["images"][0]
            prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
            answer = r["conversations"][1]["value"]
            p, ml = build(img, prompt + "\n" + r["_ft"], answer)
            labels_t = torch.full((1, p["input_ids"].shape[1]), -100, dtype=torch.long, device=0)
            labels_t[0, ml:] = p["input_ids"][0, ml:]
            p["labels"] = labels_t
            out = model(**p)
            out.loss.backward(); opt.step(); opt.zero_grad()
            if step % 40 == 0:
                log.append({"step": step, "loss": float(out.loss)})
                print("step %d loss %.3f" % (step, float(out.loss)), flush=True)
            step += 1
    model.save_pretrained(OUT_DIR)

    def evaluate(use_fusion):
        ok = 0
        for r in ho:
            img = r.get("image") or r["images"][0]
            prompt = r["conversations"][0]["value"].replace("<image>", "").strip()
            text = prompt + ("\n" + r["_ft"] if use_fusion else "")
            p, _ = build(img, text)
            with torch.no_grad():
                gen = model.generate(**p, max_new_tokens=260, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gen[0], skip_special_tokens=True)
            try:
                pred = json.loads(txt[txt.find("{"):txt.rfind("}") + 1]).get("severity")
            except Exception:
                pred = None
            ok += pred == r.get("label")
        return ok

    res = {"fusion_on": evaluate(True), "fusion_off": evaluate(False)}
    print("hold n", len(ho))
    for k, v in res.items():
        print("%-12s %d/%d" % (k, v, len(ho)), flush=True)
    json.dump({"element": EL, "steps": step, "log": log, "hold_n": len(ho), "ablation": res},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT_DIR)
except Exception as e:
    print("P1 FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
