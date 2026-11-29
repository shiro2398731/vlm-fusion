# projector 嵌入级融合：可行性记录

## 结论（当前）

- 显存：**可行**。8078 服务运行中（约 4.1GB）再加载一份 4bit Qwen3-VL-4B，
  成功且剩余 1.68GB（见 `scripts/projector_memtest.py` 实测）。
- 训练链路：**未实现**。需要把 CLIP/ResNet 向量经 projector 变成额外
  token 拼进 Qwen 输入序列，并做小规模训练；当前仓库只有输入信息融合（文本）。
- 决策：暂不投入。当前决策级融合在部署口径已达到 baseline 76/153→125/153、
  hold 集 12 升 2 平 0 降；projector 属“完全体”而非必要项。

## 若要实现，最小方案

1. 取每样本 CLIP/ResNet 向量（已有探针，向量现成）
2. projector：Linear(d, k*H) → 展成 k 个 token（H 为 Qwen 隐藏维度）
3. 在语言模型 embedding 层前拼接 k 个投影 token（hooks 或 inputs_embeds）
4. 冻结 Qwen 与 LoRA，只训练 projector（每元素几百条样本）
5. 用 teacher forcing 在元素训练 JSON 上做 SFT 式损失
6. 验证：同分布 + hold/外部日期，与决策级融合对比

## 风险

- 需要改 transformers 前向（视觉 token 与文本 token 合并时机）
- 8GB 下 batch 只能 1，训练时间长
- 语义支路文本注入已被证明会拖累，projector 是否真能更好需实验验证

## 实测补充（2026-11-28 深夜）

- 服务运行中再加载一份 4bit 基座：成功，剩余 1.68GB（`scripts/projector_memtest.py`）
- 对该第二份模型做一次前向+反向（文本样本）：峰值显存 5.28GB，
  同时服务在跑时 free 变成 0.00GB，处于临界
- 结论：**projector 训练必须先停 8078 服务**；单独运行时 5.28GB 峰值在 8GB 内可行
- 训练链路仍未实现，预计单元素（coral）原型需要：
  停服 → 加载 4bit → 构造 projector 与 token 拼接 → 数十步 SFT → 恢复服务

## 原型结果（2026-11-29 凌晨）

`scripts/projector_train_proto.py` 跑通：

- 结构：CLIP 图像嵌入（512）→ Linear(512 → 4×H) → 4 个软 token → 拼在 Qwen 输入嵌入前
- 训练：冻结 Qwen（4bit），只训 projector，文本教师强制
- 3 步 loss：1.945 → 1.920 → 1.804
- 峰值显存 5.17 GB（停服后），结束后余 1.89 GB
- 注意：原型未接视觉像素（图像信息只经 CLIP 向量→projector 进入模型），
  loss 下降仅证明链路可训练，不代表效果

结论：嵌入级融合机制**可跑通**；要做成可用版本需
（1）把图像像素也接入（或确认只用 CLIP 特征即可），
（2）扩大训练样本与步数，（3）与决策级融合做同分布/外部对比。

## 扩展训练结果（2026-11-29 上午）

- 训练 40 个 coral 样本（文本教师强制 + CLIP→projector→4 软 token）
- loss：step10 1.544 → step20 1.350 → step30 1.129，权重保存 `outputs/projector_coral.pt`
- hold 生成评估：8 张全部输出空文本，severity 解析 0/8

结论：**只靠 CLIP 向量软 token、不传图像像素，生成阶段不可用**。
原因推断：训练时只做文本教师强制，模型没有从图像 token 学到“看图”，
生成时也没有 pixel_values，Qwen 视觉通路未激活。
下一步必须把图像像素一起接入（processor 的 pixel_values 与 inputs_embeds 合并），
或改为在语言模型 embedding 层拼接视觉 token，而不是完全绕开视觉塔。

## 接图像像素的尝试（2026-11-29 中午，失败）

思路：在输入序列前插 K=4 个占位 token，用 embedding forward hook 换成 CLIP 投影向量，
这样视觉塔仍走 pixel_values 正常通道。

两次尝试：
1. 直接文本拼 `<image>`：processor 未生成图像 token → `tokens: 0, features: 144`
2. 改 chat template（image content）：图像 token 出现了，但 forward 报
   `mask [331] 与 indexed tensor [327] 形状不一致`

结论：**前缀占位 token 注入与 Qwen3-VL 内部视觉 token 合并逻辑冲突**；
要接图像像素，必须修改模型 forward / 直接构造 inputs_embeds 并在视觉合并后插入，
属于模型级改动，当前仓库不走这条（超出“特征作为信息输入”的范围）。
复现脚本：`scripts/projector_vision.py`。

## 完全体 projector 原型（2026-11-29 中午）

实现路径（已跑通）：
1. processor 生成 `input_ids + pixel_values + image_grid_thw`
2. 手动调用视觉塔取图像特征，粘贴进 image token 位置（`inputs_embeds`）
3. CLIP 向量 → Linear → 4 个 soft token，拼在序列最前
4. 直接调用 `Qwen3VLForConditionalGeneration(inputs_embeds=..., labels=...)` 训练
5. 生成用 `model.generate(inputs_embeds=...)`

结果：
- 60 个 coral 训练样本，10 步一次训练；loss 正常下降
- 均衡 hold（none/alert1/alert2 各 2 张）：**2/6**
- 对比：baseline 4/6、决策级融合 6/6（同批）
- 之前“8/8”是 hold 前 8 张全是 alert1 的假象，已作废

结论：完全体链路工程上跑通，但 60 样本、10 步远远不够；
需要扩大样本/步数、考虑 deepstack 视觉特征、projector 结构调优。
当前仍以决策级融合为部署方案。

## 完全体 projector 结论（2026-11-29 傍晚）

| 版本 | 训练 | 均衡 hold |
|---|---|--:|
| v1 纯 CLIP 软 token | 10 步 | 0/8（输出空） |
| v2 完全体（视觉手工合并） | 60 样本/10 步 | 8/8 → 后证实是 hold 前 8 张全 alert1 的假象 |
| v2 均衡复评 | 60 样本/10 步 | 2/6 |
| v3 标准 assistant 头 | 240 样本/2 轮 | 3/6 |
| v4 K=16 + MLP | 300 样本/1 轮 | 2/6 |
| **消融：学到的 vs 全零 vs 随机 soft token** | 同一权重 | **3/6 ≡ 3/6 ≡ 3/6** |

结论：**前缀软 token 根本没有被模型利用**——消融三种条件完全一致，
3/6 来自基座自身看图，与 projector 无关。继续扩量不会改变结论。

下一步（工程选项）：
1. 层内门控 adapter：在若干 Transformer 层对特征 token 做 cross-attention，而不是前缀拼接
2. 把特征变成“真实文本”（探针概率/统计量）——已证明文本级弱，但可作为兜底
3. 维持决策级融合（当前部署，24 元素 76→125）

当前部署不变。

## 层内门控 cross-attention 结果（2026-11-29 下午）

| 条件 | 均衡 hold |
|---|--:|
| 门控开 + 真实 CLIP 特征 | **0/6** |
| 门控关 | 3/6 |
| 随机特征 | 2/6 |
| 全零特征 | 3/6 |

训练 240 样本×2 轮，loss 0.06–0.5；门控值几乎不动（0.50→0.49），
说明 adapter 没有学会“用特征”，真实特征反而伤害。

结论：层内 cross-attn 注入同样失败；下一步试**视觉特征级融合**
（image_embeds += gate·projector(CLIP)），正在跑。

## 视觉特征级融合结果（2026-11-29 傍晚）

| 条件 | 均衡 hold |
|---|--:|
| 学到的特征偏置 | 3/6 |
| 门控关（无偏置） | 3/6 |
| 特征全零 | 3/6 |
| 随机特征 | 2/6 |

训练 240 样本×2 轮，loss 0.04–0.18，gate 0.50→0.50（没学动）。
学到的 = 关掉 = 全零 → **视觉特征偏置同样没有被模型利用**。

## 三条注入路总结

1. 前缀软 token：学到的 = 全零 = 随机 = 3/6
2. 层内门控 cross-attn：真实特征 0/6（反伤），关掉 3/6
3. 视觉特征偏置：学到的 = 关掉 = 全零 = 3/6

共同结论：在 8GB、4B、小样本条件下，**把 CLIP 特征注入基座内部没有可测收益**；
基座的判读主要由它自己的视觉塔+先验决定。决策级融合仍是唯一稳定增益方案。

要做真正的“特征进基座”，需要：
- 更大规模的三路条件 SFT（LoRA 级，不是 adapter 级）
- 或换成可训练的融合分类头/门控堆叠（在特征层面，不动基座）
