# 联合 LoRA 上线说明（joint 模式）

## 机制

- serve.py 新增 `joint` adapter：加载 `outputs/lora_multi_element`（一个 adapter 覆盖多元素）
- `/api/predict` 增加表单字段 `adapter=joint`：元素标签进 prompt（`[element: X] 原prompt`），
  融合分数以训练时相同格式追加（`\nFusion scores: ...`），不额外加说明段
- pipeline 新增 `fusion.mode: [joint]`：先算深度融合分数，再调用 joint 推理，来源标 `joint`
- 配置示例：`configs/fusion_joint.yaml`（coral/uvai/snowstorm/gpm_nt/wildfire_smoke）

## 验证（joint 在线推理 vs 离线评估）

| 元素 | 在线 joint | 离线评估 |
|---|--:|--:|
| coral_dhw | 6/6 | 6/6 |
| snowstorm | 7/8 | 7/8 |
| gpm_nt | 6/6 | 6/6 |
| wildfire_smoke | 7/8 | 7/8 |
| uvai_dust | 8/8 | 8/8 |

关键修复：serve 原先生成时加 `repetition_penalty=1.05` 和额外说明段，与训练分布不一致，
导致 wildfire_smoke 只有 5/8；改为 joint 走 `rep_penalty=1.0` + 纯格式后对齐到 7/8。

## 现状

- `fusion_best.yaml` 仍为 33/38（deep/stack/规则），joint 作为**可选模式**保留
- joint 优点：一个 adapter 覆盖多元素，便于单模型部署；缺点：个别元素（wildfire）仍失效
- 启动：`VLM_JOINT` 可改 adapter 路径，默认 `C:\vlm-fusion\outputs\lora_multi_element`

## joint 与 deep/stack 对比（代表元素）

| 元素 | joint 在线 | deep val | 结论 |
|---|--:|--:|---|
| coral_dhw | 6/6 | 96.6% | joint 略优/持平 |
| uvai_dust | 8/8 | 100% | 持平 |
| snowstorm | 7/8（87.5%） | 96.5% | deep 更好 |
| gpm_nt | 6/6 | 100% | 持平 |
| wildfire_smoke | 7/8（87.5%） | 95.1% | deep 更好 |

结论：joint 是“单 adapter 覆盖多元素”的可选部署方案，质量上不普遍优于 deep/stack；
`fusion_best.yaml` 维持 33/38，joint 走 `configs/fusion_joint.yaml`。

## joint 推理守卫（2026-12-01 傍晚）

在 `_run_joint` 加两道守卫：
1. 标签合法性：joint 输出不在该元素标签集 → 回退 deep top（`joint_fallback_label`）
2. 高置信 deep：joint 与 deep 冲突且 deep 置信 ≥ guard_tau（默认 0.9）→ 回退 deep（`joint_fallback_deep`）

效果（每类 2 张）：

| 元素 | 守卫前 | 守卫后 |
|---|--:|--:|
| wildfire | 0/4 | **4/4**（全走标签守卫） |
| haze | 4/6 | **6/6**（3 张走 deep 守卫） |
| green_tide | 3/6 | 3/6 |
| coral / uvai / snowstorm / gpm / wildfire_smoke | 6/6、8/8、7/8、6/6、7/8 | 不变 |

注意：guard_tau 降到 0.6 会让 green_tide 掉到 2/6，默认保持 0.9。

## green_tide 说明

green_tide 的 joint 输出（clean_water/green_tide/patchy）都是合法标签，
标签守卫与 deep 冲突守卫都无法纠正（guard_tau=0.6 反而导致 2/6）。
该元素 joint 不推荐使用；部署用 deep（83.7%）。
