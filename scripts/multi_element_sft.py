# -*- coding: utf-8 -*-
"""多元素联合训练：元素标签 + 图 + 深度融合分数 → 单个 LoRA。"""
import gc, json, os, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
PROBES = r"C:\vlm-fusion\outputs\probes"
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
OUT_DIR = r"C:\vlm-fusion\outputs\lora_multi_element"
OUT_LOG = r"C:\vlm-fusion\outputs\lora_multi_element_log.json"
CACHE = r"C:\vlm-fusion\outputs\fusion_text_cache.json"

ELEMENTS = {
    "coral_dhw": 80,
    "sea_ice_amsr2": 40,
    "uvai_dust": 40,
    "haze": 60,
    "wind_gale": 40,
}
CAP = int(os.environ.get("CAP", "20"))
if os.environ.get("ALL_ELEMENTS", "0") == "1":
    import yaml
    _cfg = yaml.safe_load(open(r"C:\vlm-fusion\configs\fusion_best.yaml", encoding="utf-8"))
    ELEMENTS = {el: CAP for el in _cfg
                if os.path.exists(os.path.join(NET_DIR, el + "_deep.pt"))}
EPOCHS = int(os.environ.get("EPOCHS", "1"))
LR = float(os.environ.get("LR", "2e-4"))
LORA_DROPOUT = float(os.environ.get("LORA_DROPOUT", "0.05"))
GRAD_CLIP = float(os.environ.get("GRAD_CLIP", "0"))
SUFFIX = os.environ.get("SUFFIX", "")
if SUFFIX:
    OUT_DIR = OUT_DIR + "_" + SUFFIX
    OUT_LOG = OUT_LOG[:-5] + "_" + SUFFIX + ".json"

try:
    from features.base import FeatureBundle
    from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                     DinoProbeExtractor)
    from fusion.net import DeepFusion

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

    train_items = []
    eval_sets = {}
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    for el, cap in ELEMENTS.items():
        net_path = os.path.join(NET_DIR, el + "_deep.pt")
        ck = torch.load(net_path, map_location="cpu")
        labels = [str(x) for x in ck["labels"]]
        net = DeepFusion(ck["dims"], len(labels))
        net.load_state_dict(ck["state"]); net.eval()
        encs = {
            "clip": ClipProbeExtractor(probe_path=os.path.join(PROBES, el + "_clip_probe.joblib")),
            "resnet": ResNetProbeExtractor(probe_path=os.path.join(PROBES, el + "_resnet_probe.joblib")),
            "dino": DinoProbeExtractor(probe_path=os.path.join(PROBES, el + "_dinov2_probe.joblib")),
        }
        for e in encs.values():
            e.load()

        def fusion_text(img):
            xs = []
            for name, ex in encs.items():
                b = ex.extract(FeatureBundle(element=el, image_path=img))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
            with torch.no_grad():
                probs = net.predict_proba(xs)[0].tolist()
            pairs = sorted(zip(labels, probs), key=lambda p: -p[1])
            return "Fusion scores: " + ", ".join("%s=%.3f" % p for p in pairs)

        tr = rows_of(el, "", cap)
        for r in tr:
            r["_el"] = el
            _img = r.get("image") or r["images"][0]
            _k = "%s|%s" % (el, _img)
            if _k not in cache:
                cache[_k] = fusion_text(_img)
            r["_ft"] = cache[_k]
        train_items += tr
        ev = rows_of(el, "_val", 2)
        for r in ev:
            r["_el"] = el
            _img = r.get("image") or r["images"][0]
            _k = "%s|%s" % (el, _img)
            if _k not in cache:
                cache[_k] = fusion_text(_img)
            r["_ft"] = cache[_k]
        eval_sets[el] = ev
        json.dump(cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)
        print("%-16s train %d eval %d" % (el, len(tr), len(ev)), flush=True)
        del encs, net, ck
        gc.collect(); torch.cuda.empty_cache()

    import random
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
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=LORA_DROPOUT,
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                            bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    def build(img, text):
        tmpl = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
            tokenize=False, add_generation_prompt=True)
        im = Image.open(img).convert("RGB")
        w, h = im.size
        m = max(w, h)
        if m > 512:
            im = im.resize((max(1, int(w * 512 / m)), max(1, int(h * 512 / m))))
        p = proc(text=[tmpl], images=[im], return_tensors="pt")
        return {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}, tmpl

    log = []
    step = 0
    for ep in range(EPOCHS):
        for r in train_items:
            img = r.get("image") or r["images"][0]
            prompt = "[element: %s] " % r["_el"] + \
                     r["conversations"][0]["value"].replace("<image>", "").strip()
            answer = r["conversations"][1]["value"]
            p0, tmpl = build(img, prompt + "\n" + r["_ft"] + "\n" + answer)
            ans_ids = tok(answer, add_special_tokens=False).input_ids
            labels = torch.full((1, p0["input_ids"].shape[1]), -100, dtype=torch.long, device=0)
            if ans_ids:
                labels[0, -len(ans_ids):] = p0["input_ids"][0, -len(ans_ids):]
            p0["labels"] = labels
            out = model(**p0)
            out.loss.backward()
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], GRAD_CLIP)
            opt.step(); opt.zero_grad()
            if step % 25 == 0:
                log.append({"step": step, "element": r["_el"], "loss": float(out.loss)})
                print("step %d %-16s loss %.3f" % (step, r["_el"], float(out.loss)), flush=True)
            if step and step % 200 == 0:
                model.save_pretrained(OUT_DIR + "_ckpt")
                json.dump({"step": step, "log": log},
                          open(OUT_LOG + ".partial", "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
            step += 1
    model.save_pretrained(OUT_DIR)

    def evaluate(el, use_fusion):
        ok = 0
        for r in eval_sets[el]:
            img = r.get("image") or r["images"][0]
            prompt = "[element: %s] " % el + \
                     r["conversations"][0]["value"].replace("<image>", "").strip()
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

    res = {}
    for el in ELEMENTS:
        on = evaluate(el, True)
        off = evaluate(el, False)
        res[el] = {"n": len(eval_sets[el]), "fusion_on": on, "fusion_off": off}
        print("%-16s fusion_on %d/%d  fusion_off %d/%d" % (
            el, on, len(eval_sets[el]), off, len(eval_sets[el])), flush=True)
    json.dump({"train_n": len(train_items), "steps": step, "log": log, "eval": res},
              open(OUT_LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", OUT_DIR)
except Exception as e:
    print("MULTI FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
