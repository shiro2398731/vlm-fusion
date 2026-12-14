# 遥感灾害识别灾种库 v2

把不同遥感源的**物理量**渲染成带色标的指数图；在 v1（图像直接进 Qwen）的基础上，v2 增加三路深度特征和可训练融合层，再由 Qwen 结合融合结果判读。

- **38 个灾种**（灾种 × 采集源），覆盖 10 类采集方式
- v2 配置：38/38 全部启用三路融合（22 个深度融合网络、13 个特征堆叠、2 个 InSAR 数值规则 + 1 个探针决策）
- 部署测试：原 33 灾种配置 112/204 → **169/204**；全 38 灾种 **206/230**（22 个 deep 全部自适应门控，旧版 195/230）
- 日期独立数据：26 个灾种、150 个样本判对 **146 个**
- 外部时段复核：7 个灾种 4 升 3 平 0 降

> 输入边界：模型吃的是**渲染后的指数图**（带色标），不是原始卫星影像或任意照片。

> 术语统一按 [docs/术语表.md](docs/术语表.md)：文档与界面用“灾种”，代码字段仍为 `element`。

## 一、架构

```
指数渲染图
  ├─ 语义：CLIP ViT-B/32（512 维）
  ├─ 视觉：ResNet50（2048 维）
  └─ 视觉：DINOv2-small（384 维）
        ↓ 三路并发
  融合层：深度融合网络 / 特征堆叠 / InSAR 数值规则
        ↓
  Qwen3-VL-4B：结合融合分数与图做协同判读
        ↓
  结构化 JSON（含强度 0–100）→ 逆地理编码 → 中文研判
```

融合模式在配置里按灾种指定：

| 模式 | 做法 |
|---|---|
| `deep` | 三路嵌入 → 逐路投影 → 门控融合 → 分类头（22 灾种） |
| `stack` | 三路探针分数 → 逻辑回归（13 灾种） |
| `decision` | InSAR 数值阈值规则 2 个，探针决策 1 个（flare） |
| `joint` | 融合分数文本 + 联合 LoRA 协同判读（可选） |
| `text` | 只用 v1 图像模型（保留兼容） |

每个灾种的模型选择、权重路径、阈值写在 `configs/fusion_best.yaml`。

当前默认配置是“逐灾种择优混合版”：16 个灾种用自适应门控网络（物理特征 + 三路深度特征，逐样本门控），6 个保留旧深度融合网络，16 个 stack/规则灾种不变。

- `configs/fusion_best.yaml`：默认（混合，200/230）
- `configs/fusion_gate.yaml`：纯门控版（197/230）
- `configs/fusion_best_v2_0.yaml`：旧版（195/230，留档）

## 二、结果速览

| 指标 | 结果 |
|---|---|
| v2 配置灾种 | 38 / 38 全部启用融合 |
| 原 33 灾种配置 · 部署测试 | 112/204 → **169/204** |
| 全 38 灾种 · 部署测试 | **206/230** |
| 26 灾种 · 日期独立数据 | **146/150** |
| 外部时段复核 | 4 升 3 平 0 降 |
| 强度输出 | 0–100 连续值 + 五档 |

说明：部署测试每灾种每类取 2 张渲染图。训练图与测试图没有重复；部分灾种与训练同日期（同分布口径），另有 26 个灾种用日期完全错开的数据单独验证。

v1 的质量审计结果（38/38 通过、端到端自测 38/38）保留在 `docs/` 的历史报告中。

## 三、快速开始

```bash
git clone https://github.com/shiro2398731/vlm-fusion
cd vlm-fusion
pip install -r requirements.txt
```

权重与标签从 Releases 获取，解压到 `outputs/`（探针、融合网络、堆叠模型、联合 LoRA）。

启动服务：

```bash
python -m uvicorn scripts.serve:app --host 127.0.0.1 --port 8078
```

打开 `http://127.0.0.1:8078/`，选灾种、上传渲染图、勾选“启用融合”即可。

接口方式：

```bash
curl -X POST http://127.0.0.1:8078/api/predict \
  -F element=gpm_nt -F fusion=1 -F file=@样例图.png
```

返回的 `prediction` 里包含 `severity`、`severity_source`（deep/stack/rule/qwen）、`intensity`、`intensity_band`。

## 四、训练与评测

```bash
# 三路探针（每灾种）
python scripts/train_probes.py <element>

# 深度融合网络 / 特征堆叠
python scripts/train_fusion_net.py <element>
python scripts/train_ensemble.py <element>

# 生成配置、回归
python scripts/gen_best_config.py
python scripts/validate_best_config.py

# 部署测试（低显存：探针走 CPU）
VLM_FEATURE_DEVICE=cpu python scripts/eval_config_deployment.py

# 日期独立数据评测
python scripts/eval_clean_hold.py

# 联合 LoRA（可选能力）
python scripts/multi_element_sft.py
python scripts/eval_joint_all.py

# 演示对照
python scripts/run_demo.py
```

## 五、数据与灾种

38 个灾种按采集方式分布：

| 采集方式 | 灾种数 | 例子 |
|---|--:|---|
| 光学 | 7 | 洪水、干旱、绿潮、积雪、水华 |
| 热红外 | 7 | 野火、ENSO、海洋热浪、珊瑚白化 |
| 大气 | 5 | 野火烟羽、沙尘、火山 SO₂、雾霾 |
| 被动微波 | 4 | 内涝、积雪当量、海冰、暴雪 |
| SAR | 4 | 地震形变、地面沉降、地下水、洪水 |
| 测高 | 3 | 海岸高水位、巨浪 |
| 雷达降水 | 3 | 暴雨、洪水、台风降水 |
| 重力 | 2 | 干旱、地下水 |
| 空间天气 | 2 | 太阳耀斑、地磁暴 |
| 散射计 | 1 | 海上大风 |

逐灾种定义见 `docs/附件二_全灾种结果矩阵.md`，数据来源与渲染方式见 `docs/实验报告`（第一阶段）。

## 六、已知边界

1. **特征级协同未成功。** 把融合向量直接输入大模型试了六种方式（前缀 token、多灾种 LoRA、文本嵌入叠加、扩大训练量、第 18/24 层交叉注意力、冻结大模型只训前缀），结果与全零向量、不加向量基本一致。当前的大模型协同停留在“融合分数文本”这一级。
2. **数据量限制。** 水华灾种的 heavy 等级在训练集里没有样本；绿潮在当前特征下停在 83.7%，加宽网络或增加轮数都没有提升。
3. **验证口径。** 部署测试与训练无重复图像，但部分灾种同日期；26 个灾种有日期独立数据（146/150），其余 12 个只能算同分布验证。
4. **输入限制。** 只接受渲染后的指数图，不接受原始影像；原始影像到渲染的自动化仍是脚本级。

## 七、文档

| 内容 | 文件 |
|---|---|
| 阶段性报告 | `docs/阶段性报告.md` |
| 交付说明 | `docs/v2_交付说明.md` |
| 验收报告 | `docs/附件三_全链路验收报告.md` |
| 项目总览 | `docs/项目总览_v2.md` |
| 工程交接 | `docs/交接说明.md` |
| 负结果记录 | `docs/多灾种联合训练.md` |

## 八、目录

```
configs/         逐灾种融合配置
features/        三路特征提取器
fusion/          深度融合网络
pipeline.py      按配置执行融合的评测链路
scripts/         训练、评测、服务、演示脚本
outputs/         探针 / 融合网络 / 堆叠 / LoRA（不入库，走 Releases）
docs/            报告与设计文档
```

## 九、许可

MIT，见 `LICENSE`。

---

历史版本：v1（单图 + 每灾种 LoRA）的设计与结果见 `docs/实验报告`，本 README 不再展开。
