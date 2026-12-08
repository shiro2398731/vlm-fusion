# -*- coding: utf-8 -*-
"""元素级多模态管线：物理 + 视觉 + 语义 → 融合 → Qwen 判读。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from typing import Any, Dict, List

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import intensity as INT  # noqa: E402

from features import extractors as FE
from features.base import FeatureBundle
from fusion import layers as FL

PROMPT_DIR = os.environ.get("VLM_LF_DATA", r"C:\vlmdisaster\LLaMA-Factory\data")


def load_prompt(element: str) -> str:
    """从元素训练集文件里取判读提示词（去掉 <image> 标记）。"""
    path = os.path.join(PROMPT_DIR, "train_%s_json.json" % element)
    if os.path.exists(path):
        try:
            import json
            rows = json.load(open(path, encoding="utf-8"))
            txt = rows[0]["conversations"][0]["value"]
            return txt.replace("<image>", "").strip()
        except Exception:
            pass
    return ("Classify this remote-sensing disaster map for element %s. "
            "Output a JSON object with disaster_type, detected, source, "
            "physical_quantity, severity, numeric fields and criterion." % element)


def _composite(images: List[str]) -> str:
    """把多张图横向拼成一张，接口只收单图时使用。"""
    if len(images) == 1:
        return images[0]
    ims = [Image.open(p).convert("RGB") for p in images]
    w = sum(i.width for i in ims)
    h = max(i.height for i in ims)
    c = Image.new("RGB", (w, h), "white")
    x = 0
    for im in ims:
        c.paste(im, (x, 0)); x += im.width
    p = os.path.join(tempfile.gettempdir(), "fusion_%d.png" % os.getpid())
    c.save(p)
    return p


class ElementPipeline:
    @classmethod
    def from_yaml(cls, path: str, element: str) -> "ElementPipeline":
        """从 YAML 配置构造：文件里按元素分节。"""
        import yaml
        cfg_all = yaml.safe_load(open(path, encoding="utf-8")) or {}
        if element not in cfg_all:
            raise KeyError("element not in config: %s" % element)
        cfg = dict(cfg_all[element])
        cfg["element"] = element
        return cls(cfg)

    def __init__(self, cfg: Dict[str, Any]) -> None:
        cfg = dict(cfg)
        if cfg.get("enabled") is False:
            cfg = {"element": cfg.get("element"),
                   "numeric": {"extractor": "none"},
                   "visual": {"extractor": "none"},
                   "semantic": {"extractor": "none"},
                   "fusion": {"mode": ["text", "image"]}}
        self.cfg = cfg
        self.element = cfg.get("element")
        num = cfg.get("numeric") or {}
        vis = dict(cfg.get("visual") or {})
        vis_name = vis.pop("extractor", "none")
        sem = dict(cfg.get("semantic") or {})
        self.numeric = FE.build(num.get("extractor", "numeric"),
                                scale=num.get("scale"), fields=num.get("fields"))
        self.visual = FE.build(vis_name, **vis)
        sem_name = sem.pop("extractor", "none")
        self.labels = sem.pop("labels", []) or []
        if sem_name == "clip_probe":
            sem.setdefault("element", self.element)
        self.semantic = FE.build(sem_name, labels=self.labels, **sem)
        modes = cfg.get("fusion", {}).get("mode", ["text+image"]) or []
        if "stack" in modes:
            class _StackFusion:
                mode = "stack"
            self.fusion = _StackFusion()
        elif "deep" in modes:
            class _DeepFusionMode:
                mode = "deep"
            self.fusion = _DeepFusionMode()
        elif "joint" in modes:
            class _JointMode:
                mode = "joint"
            self.fusion = _JointMode()
        elif "ensemble" in modes:
            class _EnsembleMode:
                mode = "ensemble"
            self.fusion = _EnsembleMode()
        else:
            self.fusion = FL.build(modes, **dict(cfg.get("fusion") or {}))
        # 判读 LLM：local（本机 serve）| api（OpenAI 兼容视觉接口）
        self.llm_cfg = dict(cfg.get("llm") or {})
        self.llm = None

    def _predict(self, api: str, element: str, image: str, extra_text: str):
        backend = self.llm_cfg.get("backend", "local")
        if backend == "api":
            if self.llm is None:
                from llmeval import LLMClient
                self.llm = LLMClient(backend="api",
                                     base_url=self.llm_cfg.get("base_url", ""),
                                     api_key=self.llm_cfg.get("api_key", ""),
                                     model=self.llm_cfg.get("model", ""),
                                     timeout=self.llm_cfg.get("timeout", 120))
            prompt = load_prompt(element)
            if extra_text:
                prompt = prompt + "\n\nAdditional features:\n" + extra_text
            txt = self.llm.chat_image(prompt, image, max_tokens=self.llm_cfg.get("max_tokens", 512))
            try:
                s = txt[txt.find("{"):txt.rfind("}") + 1]
                return {"prediction": json.loads(s), "raw": txt}
            except Exception:
                return {"prediction": {}, "raw": txt}
        return self._predict_local(api, element, image, extra_text)

    def _rule_label(self, stats):
        """数值规则：直接从物理统计量判等级（如 InSAR |median_mm|>=5）。"""
        fc = dict(self.cfg.get("fusion") or {})
        rule = fc.get("rule")
        if not rule or not stats:
            return None, None
        v = stats.get(rule.get("field"))
        if v is None:
            return None, None
        try:
            v = float(v)
        except Exception:
            return None, None
        if rule.get("abs"):
            v = abs(v)
        bands = rule.get("bands")
        if bands:
            for b in bands:
                hi = b.get("max")
                if hi is None or v <= float(hi):
                    return b.get("label"), v
            return bands[-1].get("label"), v
        thr = float(rule.get("threshold", 0))
        hit = v >= thr if rule.get("op", ">=") == ">=" else v < thr
        return (rule.get("high") if hit else rule.get("low")), v

    def run(self, image_path: str, api: str, element: str, stats=None) -> Dict[str, Any]:
        bundle = FeatureBundle(element=element, image_path=image_path,
                               physical_stats=stats or {})
        bundle = self.numeric.extract(bundle)
        bundle = self.visual.extract(bundle)
        bundle = self.semantic.extract(bundle, labels=self.labels)
        rule_label, rule_value = self._rule_label(stats or {})

        if getattr(self.fusion, "mode", "") == "stack":
            return self._run_stack(api, element, image_path, bundle)

        if getattr(self.fusion, "mode", "") == "deep":
            return self._run_deep(api, element, image_path, bundle)

        if getattr(self.fusion, "mode", "") == "joint":
            return self._run_joint(api, element, image_path, bundle)

        if getattr(self.fusion, "mode", "") == "ensemble":
            return self._run_ensemble(api, element, image_path, bundle)

        if getattr(self.fusion, "mode", "") == "decision":
            pred = self._predict(api, element, image_path, "")
            base = dict(pred.get("prediction") or pred)
            fc = dict(self.cfg.get("fusion") or {})
            tau = float(fc.get("tau", 0.8))
            src = fc.get("source", "semantic")
            scores = bundle.semantic_scores if src == "semantic" else bundle.visual_scores
            if rule_label is not None:
                base["base_severity"] = base.get("severity")
                base["severity"] = rule_label
                base["severity_source"] = "rule"
                base["rule_value"] = rule_value
            elif scores:
                top = max(scores, key=scores.get)
                if scores[top] >= tau:
                    base["base_severity"] = base.get("severity")
                    base["severity"] = top
                    base["severity_source"] = "probe"
                    base["probe_conf"] = round(float(scores[top]), 3)
                else:
                    base["severity_source"] = "qwen"
                    base["probe_conf"] = round(float(scores[top]), 3)
            return {"fusion": "", "meta": bundle.meta, "prediction": base}

        fused = self.fusion.compose(bundle)
        img = _composite(fused.images)
        pred = self._predict(api, element, img, fused.text)
        if rule_label is not None:
            inner = pred.get("prediction") if isinstance(pred, dict) and "prediction" in pred else pred
            if isinstance(inner, dict):
                inner["base_severity"] = inner.get("severity")
                inner["severity"] = rule_label
                inner["severity_source"] = "rule"
                inner["rule_value"] = rule_value
        return {"fusion": fused.text, "meta": bundle.meta, "prediction": pred}

    def _deep_scores(self, element, image_path, stats=None, return_feats=False):
        """三路嵌入（+物理特征）→ DeepFusion 概率（deep / joint 共用）。"""
        import numpy as np
        import torch
        from fusion.net import DeepFusion
        from features.base import FeatureBundle
        from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                         DinoProbeExtractor)
        fc = dict(self.cfg.get("fusion") or {})
        ck = torch.load(fc["net"], map_location="cpu")
        labels = [str(x) for x in ck["labels"]]
        dims = ck["dims"]
        paths = ck.get("paths") or {}
        cache = getattr(self, "_deep_encoders", None)
        if cache is None:
            cache = {}
            for name, path in paths.items():
                if not path:
                    continue
                if name == "clip":
                    ex = ClipProbeExtractor(probe_path=path)
                elif name == "resnet":
                    ex = ResNetProbeExtractor(probe_path=path)
                else:
                    ex = DinoProbeExtractor(probe_path=path)
                ex.load()
                cache[name] = ex
            self._deep_encoders = cache
        xs = []
        for name in ("clip", "resnet", "dino"):
            ex = cache[name]
            b = ex.extract(FeatureBundle(element=element, image_path=image_path))
            v = b.semantic_vector if name == "clip" else b.visual_vector
            xs.append(torch.tensor(np.asarray(v, dtype=np.float32)).reshape(1, -1))
        phys = None
        phys_dim = int(ck.get("phys_dim", 0) or 0)
        if phys_dim:
            fields = ck.get("phys_fields") or []
            mu = np.asarray(ck.get("phys_mu") or [0.0] * phys_dim, dtype=np.float32)
            sd = np.asarray(ck.get("phys_sd") or [1.0] * phys_dim, dtype=np.float32)
            sd = np.where(sd > 1e-6, sd, 1.0)
            vals, has = [], 0.0
            for f in fields:
                try:
                    v = float((stats or {}).get(f))
                    vals.append((v - float(mu[len(vals)])) / float(sd[len(vals)]))
                    has = 1.0
                except (TypeError, ValueError):
                    vals.append(0.0)
            vals.append(has)
            phys = torch.tensor([vals], dtype=torch.float32)
        net = DeepFusion(dims, len(labels), hidden=int(ck.get("hidden", 256)),
                         phys_dim=phys_dim, gate_mode=ck.get("gate_mode", "none"))
        net.load_state_dict(ck["state"])
        net.eval()
        with torch.no_grad():
            probs = net.predict_proba(xs, phys)[0].tolist()
        pairs = sorted(zip(labels, probs), key=lambda p: -p[1])
        top, conf = pairs[0]
        extra = "Deep fusion scores: " + ", ".join("%s=%.3f" % p for p in pairs)
        if return_feats:
            return pairs, top, conf, extra, xs
        return pairs, top, conf, extra

    def _physical_estimate(self, element, image_path, feats=None):
        """融合特征 → 物理量回归（可选，配置 physical_regressor 时启用）。"""
        import joblib
        import numpy as np
        import torch
        from features.base import FeatureBundle
        from features.extractors import (ClipProbeExtractor, ResNetProbeExtractor,
                                         DinoProbeExtractor)
        fc = dict(self.cfg.get("fusion") or {})
        path = fc.get("physical_regressor")
        if not path:
            return None
        reg = joblib.load(path)
        cache = getattr(self, "_deep_encoders", None)
        if cache is None:
            cache = {}
            for name, p in (reg.get("paths") or {}).items():
                if name == "clip":
                    ex = ClipProbeExtractor(probe_path=p)
                elif name == "resnet":
                    ex = ResNetProbeExtractor(probe_path=p)
                else:
                    ex = DinoProbeExtractor(probe_path=p)
                ex.load()
                cache[name] = ex
            self._deep_encoders = cache
        if feats is not None:
            vec = [np.asarray(x, dtype=np.float32).reshape(-1) for x in feats]
        else:
            vec = []
            for name in ("clip", "resnet", "dino"):
                ex = cache[name]
                b = ex.extract(FeatureBundle(element=element, image_path=image_path))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                vec.append(np.asarray(v, dtype=np.float32))
        x = reg["scaler"].transform([np.concatenate(vec)])
        val = float(reg["model"].predict(x)[0])
        return {"value": round(val, 3), "unit": reg.get("unit", ""),
                "field": reg.get("field", ""), "model": "ridge",
                "val_mae": reg.get("mae"), "val_r2": reg.get("r2")}

    def _retrieval_appendix(self, element, image_path, feats=None, k=5):
        """可选的检索式参考案例：向量只做索引，标签作为参考文本进提示词。"""
        import numpy as np
        fc = dict(self.cfg.get("fusion") or {})
        path = fc.get("retrieval_appendix")
        if not path:
            return ""
        d = np.load(path, allow_pickle=True)
        emb = d["emb"]
        labels = [str(x) for x in d["labels"]]
        if feats is None:
            cache = getattr(self, "_deep_encoders", None)
            if cache is None:
                return ""
            vec = []
            for name in ("clip", "resnet", "dino"):
                ex = cache[name]
                b = ex.extract(FeatureBundle(element=element, image_path=image_path))
                v = b.semantic_vector if name == "clip" else b.visual_vector
                vec.append(np.asarray(v, dtype=np.float32))
            q = np.concatenate(vec)
        else:
            q = np.concatenate([np.asarray(x, dtype=np.float32).reshape(-1) for x in feats])
        q = q / (np.linalg.norm(q) + 1e-8)
        sims = emb @ q
        idx = np.argsort(-sims)[:k]
        refs = "; ".join("%s (%.2f)" % (labels[j], float(sims[j])) for j in idx)
        return ("Reference cases retrieved from the training set by feature similarity: "
                + refs + ". Use them only as supporting reference; the image and measurements decide.")

    def _run_deep(self, api, element, image_path, bundle):
        """深度融合网络：三路嵌入 → DeepFusion → 分数给 Qwen 协同判读。"""
        pairs, top, conf, extra, xs = self._deep_scores(element, image_path, getattr(bundle, "physical_stats", None), return_feats=True)
        fc = dict(self.cfg.get("fusion") or {})
        app = self._retrieval_appendix(element, image_path, xs)
        if app:
            extra = extra + "\n" + app
        pred = self._predict(api, element, image_path, extra)
        base = dict(pred.get("prediction") or pred)
        base["deep_conf"] = round(float(conf), 3)
        base["intensity"], base["intensity_band"] = INT.expected(pairs)
        est = self._physical_estimate(element, image_path, xs)
        if est:
            base["intensity_physical"] = est
        tau = float(fc.get("tau", 0.6))
        if conf >= tau:
            base["base_severity"] = base.get("severity")
            base["severity"] = top
            base["severity_source"] = "deep"
        else:
            base["severity_source"] = "qwen"
        return {"fusion": extra, "meta": bundle.meta, "prediction": base}

    def _predict_joint_local(self, api, element, image, extra_text):
        import requests
        with open(image, "rb") as f:
            r = requests.post(api.rstrip("/") + "/api/predict",
                              files={"file": f},
                              data={"element": element, "extra_text": extra_text,
                                    "adapter": "joint"},
                              timeout=600)
        return r.json()

    def _run_joint(self, api, element, image_path, bundle):
        """联合 LoRA：融合分数 + 元素标签 → 单个多元素 adapter 判读。

        守卫：joint 输出不在该元素标签集，或与高置信 deep 冲突时，回退 deep。
        """
        pairs, top, conf, extra = self._deep_scores(element, image_path, getattr(bundle, "physical_stats", None))
        fc = dict(self.cfg.get("fusion") or {})
        pred = self._predict_joint_local(api, element, image_path, extra)
        base = dict(pred.get("prediction") or pred)
        base["deep_conf"] = round(float(conf), 3)
        base["severity_source"] = "joint"
        valid = {l for l, _ in pairs}
        sev = base.get("severity")
        guard_tau = float(fc.get("guard_tau", 0.9))
        if not sev:
            base["severity"] = top
            base["severity_source"] = "joint_fallback"
        elif sev not in valid:
            base["base_severity"] = sev
            base["severity"] = top
            base["severity_source"] = "joint_fallback_label"
        elif sev != top and conf >= guard_tau:
            base["base_severity"] = sev
            base["severity"] = top
            base["severity_source"] = "joint_fallback_deep"
        return {"fusion": extra, "meta": bundle.meta, "prediction": base}

    def _stack_scores(self, element, image_path, stats=None):
        import joblib
        from features.base import FeatureBundle
        from features.extractors import (ClipProbeExtractor, DinoProbeExtractor,
                                         ResNetProbeExtractor)
        fc = dict(self.cfg.get("fusion") or {})
        stacker_path = fc["stacker"]
        is_gate = str(stacker_path).endswith(".pt")
        if is_gate:
            import numpy as np
            import torch
            from fusion.net import DeepFusion
            st = torch.load(stacker_path, map_location="cpu")
            labels = [str(x) for x in st["labels"]]
            paths = st.get("paths") or {}
            order = st.get("block_order") or list(paths)
            cache = getattr(self, "_stack_extractors", None)
            if cache is None:
                cache = {}
                for name, path in paths.items():
                    if name == "clip":
                        ex = ClipProbeExtractor(probe_path=path)
                    elif name == "dino":
                        ex = DinoProbeExtractor(probe_path=path)
                    else:
                        ex = ResNetProbeExtractor(probe_path=path)
                    ex.load()
                    cache[name] = ex
                self._stack_extractors = cache
            blocks = []
            for name in order:
                ex = cache[name]
                b = ex.extract(FeatureBundle(element=element, image_path=image_path),
                               labels=ex.labels_probe)
                sc = b.semantic_scores if name == "clip" else b.visual_scores
                blocks.append([float((sc or {}).get(str(l), 0.0)) for l in ex.labels_probe])
            xs = [torch.tensor([blk], dtype=torch.float32) for blk in blocks]
            fields = st.get("phys_fields") or []
            phys = None
            if st.get("phys_dim"):
                mu = np.asarray(st.get("phys_mu") or [0.0] * len(fields), dtype=np.float32)
                sd = np.asarray(st.get("phys_sd") or [1.0] * len(fields), dtype=np.float32)
                sd = np.where(sd > 1e-6, sd, 1.0)
                vals, has = [], 0.0
                for i, f in enumerate(fields):
                    try:
                        vals.append((float((stats or {}).get(f)) - float(mu[i])) / float(sd[i]))
                        has = 1.0
                    except (TypeError, ValueError):
                        vals.append(0.0)
                vals.append(has)
                phys = torch.tensor([vals], dtype=torch.float32)
            net = DeepFusion(st["dims"], len(labels), hidden=int(st.get("hidden", 64)),
                             phys_dim=int(st.get("phys_dim", 0) or 0),
                             gate_mode=st.get("gate_mode", "none"),
                             gate_temp=st.get("gate_temp", 1.0))
            net.load_state_dict(st["state"])
            net.eval()
            with torch.no_grad():
                proba = net.predict_proba(xs, phys)[0].tolist()
        else:
            st = joblib.load(stacker_path)
            labels = [str(x) for x in st["labels"]]
            model = st["model"]
            paths = st.get("paths") or {}
            cache = getattr(self, "_stack_extractors", None)
            if cache is None:
                cache = {}
                for name, path in paths.items():
                    if name == "clip":
                        ex = ClipProbeExtractor(probe_path=path)
                    elif name == "dino":
                        ex = DinoProbeExtractor(probe_path=path)
                    else:
                        ex = ResNetProbeExtractor(probe_path=path)
                    ex.load()
                    cache[name] = ex
                self._stack_extractors = cache
            vec = []
            for name in paths:
                ex = cache[name]
                b = ex.extract(FeatureBundle(element=element, image_path=image_path),
                               labels=ex.labels_probe)
                sc = b.semantic_scores if name == "clip" else b.visual_scores
                vec.extend([float((sc or {}).get(str(l), 0.0)) for l in ex.labels_probe])
            proba = model.predict_proba([vec])[0].tolist()
        extra = "Stack scores: " + ", ".join(
            "%s=%.3f" % (l, p) for l, p in zip(labels, proba))
        return labels, proba, extra

    def _run_stack(self, api, element, image_path, bundle):
        """特征层堆叠：三路探针分数 → 逻辑回归，置信度够则覆盖 Qwen。"""
        fc = dict(self.cfg.get("fusion") or {})
        labels, probs, extra = self._stack_scores(element, image_path, getattr(bundle, "physical_stats", None))
        idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        top, conf = labels[idx], float(probs[idx])
        pred = self._predict(api, element, image_path, "")
        base = dict(pred.get("prediction") or pred)
        tau = float(fc.get("tau", 0.0))
        base["stack_conf"] = round(conf, 3)
        base["intensity"], base["intensity_band"] = INT.expected(list(zip(labels, probs)))
        if conf >= tau:
            base["base_severity"] = base.get("severity")
            base["severity"] = top
            base["severity_source"] = "stack"
        else:
            base["severity_source"] = "qwen"
        return {"fusion": extra, "meta": bundle.meta, "prediction": base}

    def _run_ensemble(self, api, element, image_path, bundle):
        """deep + stack 概率集成：权重来自配置或 ensembles/<el>.json。"""
        fc = dict(self.cfg.get("fusion") or {})
        d_pairs, d_top, d_conf, d_extra = self._deep_scores(element, image_path, getattr(bundle, "physical_stats", None))
        s_labels, s_probs, s_extra = self._stack_scores(element, image_path, getattr(bundle, "physical_stats", None))
        wd = float(fc.get("w_deep", 0.5))
        deep = dict(d_pairs)
        stack = dict(zip(s_labels, s_probs))
        all_labels = sorted(set(deep) | set(stack))
        ens = {l: wd * deep.get(l, 0.0) + (1 - wd) * stack.get(l, 0.0) for l in all_labels}
        top = max(ens, key=ens.get)
        conf = float(ens[top])
        extra = d_extra + "\n" + s_extra + "\nEnsemble: " + ", ".join(
            "%s=%.3f" % (l, ens[l]) for l in all_labels)
        pred = self._predict(api, element, image_path, extra)
        base = dict(pred.get("prediction") or pred)
        base["ensemble_conf"] = round(conf, 3)
        tau = float(fc.get("tau", 0.6))
        if conf >= tau:
            base["base_severity"] = base.get("severity")
            base["severity"] = top
            base["severity_source"] = "ensemble"
        else:
            base["severity_source"] = "qwen"
        return {"fusion": extra, "meta": bundle.meta, "prediction": base}

    def _predict_local(self, api, element, image, extra_text):
        import requests
        with open(image, "rb") as f:
            r = requests.post(api.rstrip("/") + "/api/predict",
                              data={"element": element, "extra_text": extra_text},
                              files={"file": ("x.png", f, "image/png")},
                              timeout=180)
        try:
            return r.json()
        except Exception:
            return {"error": r.status_code, "raw": r.text[:200]}


