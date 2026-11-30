# 三路条件 LoRA 完全体：设计（2026-11-29）

## 目标

让 Qwen3-VL 在训练时真正看到三路特征（图 + 数值/物理量 + 语义/视觉特征），
而不是只在推理时做规则融合。

## 方案

1. 基座 Qwen3-VL-4B 4bit 冻结
2. 语言塔加 LoRA（r=8, alpha=16，q/k/v/o 投影）
3. CLIP 向量 → Linear(512→H) → 门控标量 g，加到视觉 token 上：
   `image_embeds += sigmoid(g) · proj(clip_vec)`
4. 训练用 inputs_embeds 路径（视觉特征手工合并，避免前缀 token 被忽略）
5. 数据：coral 元素，每类 80（共 240），2 轮，lr 2e-4

## 消融

- 训练时带特征，评估时特征开/关
- 若 feat_on ≈ feat_off，则特征仍未被利用
- 另外可跑 FEAT=0 的训练作为对照（无特征 LoRA）

## 对比基线

- baseline 4/6
- 决策级融合 6/6
- 特征层堆叠 97.7%（同分布 val）
- 均衡 hold：堆叠在 6 张上 6/6

## 显存

8GB：4bit 基座 + LoRA + 激活约 5–6GB，训练期间必须停 8078 服务。
