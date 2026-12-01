# -*- coding: utf-8 -*-
"""用指定 LoRA adapter 评估全元素（融合开/关），逐元素落盘。

环境变量：
  VLM_ADAPTER    adapter 目录（默认 outputs/lora_multi_element）
  VLM_EVAL_OUT   结果 json 路径
  VLM_ELEMENTS   可选，空格分隔元素；默认所有有 deep net 的元素
"""
import glob, json, os, re, sys, traceback
sys.path.insert(0, r"C:\vlm-fusion")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import torch

MODEL = os.environ.get(
    "VLM_MODEL",
    r"C:\vlmdisaster\models\Qwen3-VL-4B\models\Qwen--Qwen3-VL-4B-Instruct\snapshots\master")
VAL_DIR = r"C:\vlmdisaster\LLaMA-Factory\data"
CACHE = r"C:\vlm-fusion\outputs\fusion_text_cache.json"
ADAPTER = os.environ.get("VLM_ADAPTER", r"C:\vlm-fusion\outputs\lora_multi_element")
OUT = os.environ.get("VLM_EVAL_OUT", r"C:\vlm-fusion\outputs\lora_multi_element_eval_extra.json")
NET_DIR = r"C:\vlm-fusion\outputs\fusion_nets"
if os.environ.get("VLM_ELEMENTS"):
    ELEMENTS = os.environ["VLM_ELEMENTS"].split()
else:
    ELEMENTS = sorted(os.path.basename(p)[:-8]
                      for p in glob.glob(os.path.join(NET_DIR, "*_deep.pt")))

try:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import PeftModel
    from PIL import Image

    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=qc, torch_dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    cache = json.load(open(CACHE, encoding="utf-8"))
    done = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}

    def rows_of(el):
        p = os.path.join(VAL_DIR, "train_%s_json_val.json" % el)
        if not os.path.exists(p):
            return []
        rows = [r for r in json.load(open(p, encoding="utf-8"))
                if os.path.exists(r.get("image") or (r.get("images") or [""])[0])]
        by = {}
        for r in rows:
            by.setdefault(r.get("label"), []).append(r)
        return [r for lab in sorted(by) for r in by[lab][:2]]

    def eval_el(el, use_fusion):
        ok = 0
        for r in rows_of(el):
            img = r.get("image") or r["images"][0]
            prompt = "[element: %s] " % el + \
                     r["conversations"][0]["value"].replace("<image>", "").strip()
            ft = cache.get("%s|%s" % (el, img), "")
            text = prompt + ("\n" + ft if use_fusion else "")
            tmpl = proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
                tokenize=False, add_generation_prompt=True)
            p = proc(text=[tmpl], images=[Image.open(img).convert("RGB")], return_tensors="pt")
            p = {k: (v.to(0) if hasattr(v, "to") else v) for k, v in p.items()}
            with torch.no_grad():
                gen = model.generate(**p, max_new_tokens=100, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            txt = tok.decode(gen[0], skip_special_tokens=True)
            m = re.search(r'"severity"\s*:\s*"([^"]+)"', txt)
            pred = m.group(1) if m else None
            ok += pred == r.get("label")
        return ok

    for el in ELEMENTS:
        if el in done:
            continue
        n = len(rows_of(el))
        on = eval_el(el, True)
        off = eval_el(el, False)
        done[el] = {"n": n, "fusion_on": on, "fusion_off": off}
        json.dump(done, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("%-18s fusion_on %d/%d  fusion_off %d/%d" % (el, on, n, off, n), flush=True)
    print("saved", OUT, "elements", len(done))
except Exception as e:
    print("EVAL FAILED:", type(e).__name__, str(e)[:300])
    traceback.print_exc(limit=2)
print("free GB end: %.2f" % (torch.cuda.mem_get_info()[0] / 1e9))
