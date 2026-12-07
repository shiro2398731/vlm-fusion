# 绿潮 clean_water 补样本尝试（2026-12-07）

## 做法

现有 Sentinel-2 raw 只有 1 景（2024-08-30 黄海）。用整景网格切窗，筛 FAI 占比 <0.03 的窗口，补 50 张 clean_water 进训练集、15 张留出。

## 结果

| 模型 | 现有验证集 | clean 留出 |
|---|--:|--:|
| 基线 | 87.8%（clean 0/3） | clean 0/15 |
| 补样本 | 81.6%（clean 0/3） | clean 0/15 |

补样本后整体掉 6.2 个点，clean 召回没有改善。原因：所有新样本来自同一景同一天，和原 clean_water 的日期/场景分布不匹配，模型没有学到可迁移的“清水”特征。

## 结论

- 不采纳；训练集已恢复（365 张，clean_water 27）
- 要有效补 clean_water，需要多日期、多场景的 Sentinel-2 影像；单景补样本会引入场景偏置
- 新网保存在 `outputs/fusion_nets_gate_gt_clean/`，仅作实验记录

## 文件

- 补样本脚本：`scripts/green_tide_clean_supplement.py`
- 评估：`scripts/eval_green_tide_clean.py`、`outputs/green_clean_eval.log`
- 留出集：`outputs/green_tide_clean_holdout.json`

## 多日期 STAC 补样本（2026-12-07 下午）

- 从 AWS earth-search STAC 取黄海 2020–2024 夏季 Sentinel-2 场景，直接窗口读 COG，补 clean_water 30 训 + 10 留出
- 重训结果：验证集 **87.8% → 79.6%**（green_tide 25/30），clean 留出 **0/10 → 0/10**
- 结论：多日期补 clean_water 也失败，模型仍学不到 clean_water 判据；训练集已恢复（365 张）
- 新网保存在 `outputs/fusion_nets_gate_gt_multi2/`，仅实验记录
