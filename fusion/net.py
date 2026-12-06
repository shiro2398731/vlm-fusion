# -*- coding: utf-8 -*-
"""可训练的深度融合层：多路特征 → 门控 → 分类头。

门控模式：
  none     : 三路（或加物理路）直接拼接，门控不参与判级（兼容旧权重）
  static   : 每元素一组固定权重，加权后拼接
  dynamic  : 由样本自身生成权重（物理特征 + 深度特征自适应加权）

物理特征可选：phys_dim>0 时作为额外一路输入，缺失用全零 + 掩码位。
"""
import torch
import torch.nn as nn


class DeepFusion(nn.Module):
    def __init__(self, dims, n_classes, hidden=256, dropout=0.2,
                 phys_dim=0, gate_mode="none", gate_temp=1.0):
        super().__init__()
        self.gate_mode = gate_mode
        self.gate_temp = float(gate_temp)
        self.phys_dim = phys_dim
        self.paths = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden),
                          nn.GELU(), nn.Dropout(dropout))
            for d in dims
        ])
        n_paths = len(dims) + (1 if phys_dim else 0)
        if phys_dim:
            self.phys_path = nn.Sequential(
                nn.Linear(phys_dim + 1, hidden), nn.LayerNorm(hidden),
                nn.GELU(), nn.Dropout(dropout))
        self.gate = nn.Parameter(torch.zeros(n_paths))
        if gate_mode == "dynamic":
            in_dim = sum(dims) + (phys_dim + 1 if phys_dim else 0)
            self.gate_net = nn.Sequential(
                nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, n_paths))
        self.head = nn.Sequential(
            nn.Linear(hidden * n_paths, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )
        self.n_classes = n_classes

    def gate_weights(self, xs, phys=None):
        if self.gate_mode == "dynamic":
            cat = torch.cat(xs + ([phys] if phys is not None else []), dim=1)
            return torch.softmax(self.gate_net(cat) / getattr(self, "gate_temp", 1.0), dim=1)
        w = torch.softmax(self.gate, 0)
        return w.expand(xs[0].shape[0], -1)

    def forward(self, xs, phys=None):
        hs = [p(x) for p, x in zip(self.paths, xs)]
        if self.phys_dim:
            if phys is None:
                phys = torch.zeros(xs[0].shape[0], self.phys_dim + 1, device=xs[0].device)
            hs.append(self.phys_path(phys))
        if self.gate_mode == "none":
            logits = self.head(torch.cat(hs, dim=1))
            fused = sum(hs) / len(hs)
        else:
            w = self.gate_weights(xs, phys)
            weighted = [w[:, i:i + 1] * h for i, h in enumerate(hs)]
            logits = self.head(torch.cat(weighted, dim=1))
            fused = sum(weighted)
        return logits, fused

    @torch.no_grad()
    def predict_proba(self, xs, phys=None):
        logits, _ = self.forward(xs, phys)
        return torch.softmax(logits, dim=-1)
