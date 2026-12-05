# 强度回归结果（物理量百分位）

方法：三路嵌入 → 标准化 → MLP(256) → 预测物理量在训练分布中的百分位（0–100）。验证集按训练分布标定。

| 元素 | 物理量 | MAE | Spearman |
|---|--:|--:|--:|
| volcano_thermal | n_hot | 6.0 | 0.98 |
| sea_ice_amsr2 | ice_frac_pct | 3.8 | 0.97 |
| wildfire | hotspots | 10.0 | 0.97 |
| bloom_chla | p90_chla | 5.0 | 0.96 |
| sanddust | mean_aod | 7.2 | 0.95 |
| coral_dhw | max_dhw | 8.6 | 0.95 |
| snow_swe | mean_swe_mm | 9.0 | 0.94 |
| marine_heatwave | area_frac | 9.8 | 0.93 |
| haze | mean_aod | 9.1 | 0.93 |
| hurricane_rain | max_mm | 9.2 | 0.93 |
| geomagnetic | min_dst | 11.3 | 0.93 |
| gpm_nt | mean_mm | 74.0 | 0.91 |
| coastal_sla | mean_sla_percentile | 7.5 | 0.91 |
| flood_water | dark_frac | 8.5 | 0.91 |
| uvai_dust | max_uvai | 19.5 | 0.91 |
| snowstorm | snow_cm | 9.6 | 0.90 |
| flare | xrsb_flux | 9.9 | 0.90 |
| enso | sst_anomaly_c | 10.2 | 0.90 |
| iod | dmi_c | 11.2 | 0.88 |
| snow_fsc | mean_fsc | 8.9 | 0.88 |
| wave | hs_max | 11.9 | 0.87 |
| wildfire_smoke | max_uvai | 13.0 | 0.87 |
| flood_opt | water_frac | 13.5 | 0.86 |
| wind_gale | max_wind_ms | 11.2 | 0.85 |
| volcano_so2 | max_so2_du | 15.2 | 0.84 |
| waterlogging_pct | mean_sm_percentile | 8.7 | 0.80 |
| hurricane_opt | frac_cold | 88.1 | 0.59 |
| green_tide | frac_above | 24.3 | 0.57 |
| earthquake_def | median_mm | 131.6 | 0.52 |

- 元素数：29
- Spearman 中位数：0.91
- rho≥0.8：26/29

## 说明

1. 排序能力普遍可用（多数元素 Spearman ≥0.85），但部分元素绝对误差大，原因是验证集物理量分布与训练集偏移，需做分位校准或对数变换。
2. 弱项：earthquake_def（0.52）、green_tide（0.57）、hurricane_opt（0.59），需要更合适的物理量或更多样本。
3. gpm_nt 排序 rho=0.91 但 MAE=74，属于“排序对、标尺偏”，应做事后分位映射。