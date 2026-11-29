# 特征层堆叠（stacking）结果

三路探针分数（CLIP / DINOv2 / ResNet）→ 逻辑回归 → 严重度。
训练：元素训练集；验证：同元素 val（同分布）。

| 元素 | 训练/验证 | 堆叠准确率 | baseline sev | 手调决策 |
|---|--:|--:|--:|--:|
| coral_dhw | 532/88 | **97.7%** | 79.5 | 6/6 |
| bloom_chla | 372/62 | **96.8%** | 90.3 | 4/4 |
| sea_ice_amsr2 | 792/132 | **94.7%** | 65.9 | 6/6 |
| wildfire | 360/60 | **100.0%** | 100.0 | 4/4 |
| uvai_dust | 582/97 | **99.0%** | 74.2 | 6/6 |
| wave | 168/28 | **75.0%** | 53.6 | 3/3 |
| haze | 1410/235 | **92.8%** | 79.5 | 6/6 |
| wind_gale | 468/78 | **83.3%** | 48.7 | 4/4 |
| flood_water | 378/63 | **100.0%** | 81.0 | 4/4 |

## 结论

- 9 个元素全部 ≥ baseline，最大提升：wind_gale +34.6、sea_ice +28.8、uvai +24.8
- 堆叠已做成 pipeline 正式模式：`fusion.mode: [stack]` + `stacker: outputs/stackers/<el>_stack.joblib`
- 模型文件不入库（gitignored），用 `scripts/stacking_element.py <element>` 可复现
