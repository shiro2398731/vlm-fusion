# 全元素联合训练结果

训练：36 元素、每类 12 张、1256 步、1 epoch，单个 LoRA r=8。
评估：35 个元素（每类 2 张），融合开/关消融。

| 元素 | 融合开 | 融合关 | n | baseline | deep val | 当前配置 |
|---|--:|--:|--:|--:|--:|:--:|
| uvai_dust | 8 | 2 | 8 | 62.5% | 100.0% | deep |
| wildfire_smoke | 7 | 2 | 8 | 37.5% | 95.1% | stack |
| coastal_nt | 6 | 2 | 6 | 83.3% | 99.4% | stack |
| coral_dhw | 6 | 2 | 6 | 83.3% | 96.6% | stack |
| geomagnetic | 6 | 2 | 7 | 57.1% | 94.3% | deep |
| sanddust | 6 | 2 | 6 | 66.7% | 93.3% | deep |
| snowstorm | 7 | 3 | 8 | 87.5% | 96.5% | deep |
| coastal_sla | 6 | 3 | 8 | 50.0% | 93.6% | deep |
| earthquake_def | 6 | 3 | 6 | 66.7% | 91.7% | stack |
| gpm_nt | 6 | 3 | 6 | 50.0% | 100.0% | deep |
| sea_ice_amsr2 | 6 | 3 | 8 | 37.5% | 93.9% | stack |
| snow_swe | 5 | 2 | 8 | 37.5% | 93.3% | deep |
| volcano_so2 | 5 | 2 | 8 | 50.0% | 86.8% | deep |
| drought_grace | 4 | 2 | 4 | 100.0% | 100.0% | - |
| drought_ndvi_clim | 4 | 2 | 4 | 100.0% | 99.2% | stack |
| flare | 2 | 0 | 8 | 25.0% | 84.5% | decision |
| flood_opt | 6 | 4 | 6 | 100.0% | 100.0% | - |
| flood_precip_global | 2 | 0 | 8 | 25.0% | 95.3% | deep |
| flood_water | 4 | 2 | 4 | 75.0% | 100.0% | deep |
| groundwater_grace | 4 | 2 | 4 | 100.0% | 100.0% | stack |
| haze | 4 | 2 | 6 | 33.3% | 87.7% | stack |
| heatwave_lst | 4 | 2 | 4 | 75.0% | 100.0% | deep |
| hurricane_rain | 4 | 2 | 8 | 25.0% | 90.3% | stack |
| iod | 6 | 4 | 6 | 100.0% | 99.1% | - |
| marine_heatwave | 4 | 2 | 4 | 100.0% | 100.0% | - |
| sea_ice_s2_arctic | 4 | 2 | 4 | 50.0% | 100.0% | deep |
| snow_fsc | 4 | 2 | 5 | 40.0% | 93.1% | stack |
| waterlogging_pct | 5 | 3 | 6 | 66.7% | 75.0% | stack |
| wind_gale | 4 | 2 | 6 | 50.0% | 78.2% | stack |
| volcano_thermal | 4 | 3 | 4 | 75.0% | 96.0% | stack |
| wave | 4 | 3 | 8 | 25.0% | 78.6% | deep |
| enso | 6 | 6 | 6 | 100.0% | 99.5% | - |
| hurricane_opt | 4 | 4 | 6 | 50.0% | 85.7% | deep |
| wildfire | 0 | 0 | 4 | 0.0% | 100.0% | deep |
| green_tide | 3 | 4 | 6 | 83.3% | 83.7% | deep |

融合开 > 融合关：**31/35**；融合开 ≥ baseline：**34/35**。