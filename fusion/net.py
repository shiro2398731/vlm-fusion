# -*- coding: utf-8 -*-
"""可训练的深度融合层：三路嵌入 → 投影/门控 → MLP 分类头。"""
import torch
import torch.nn as nn


class DeepFusion(nn.Module):
    """CLIP / ResNet / DINOv2 三路嵌入的深度融合网络。

    dims: 每路嵌入维度（如 [512, 2048, 384]）
    n_classes: 类别数
    输出分类 logits 与融合后的表示（可给 LLM 复用）。
    """

    def __init__(self, dims, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden),
                          nn.GELU(), nn.Dropout(dropout))
            for d in dims
        ])
        self.gate = nn.Parameter(torch.zeros(len(dims)))
        self.head = nn.Sequential(
            nn.Linear(hidden * len(dims), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        self.n_classes = n_classes

    def forward(self, xs):
        hs = [p(x) for p, x in zip(self.paths, xs)]
        w = torch.softmax(self.gate, 0)
        fused = sum(wi * h for wi, h in zip(w, hs))
        logits = self.head(torch.cat(hs, dim=1))
        return logits, fused

    @torch.no_grad()
    def predict_proba(self, xs):
        logits, _ = self.forward(xs)
        return torch.softmax(logits, dim=-1)
