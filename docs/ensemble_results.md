# 深度融合 + 堆叠 集成评估

| 元素 | deep | stack | ensemble | w_deep | n |
|---|--:|--:|--:|--:|--:|
| coastal_nt | 6 | 6 | 6 | 0.0 | 6 |
| coastal_sla | 6 | 6 | 6 | 0.0 | 8 |
| coral_dhw | 6 | 6 | 6 | 0.0 | 6 |
| drought_grace | 4 | 4 | 4 | 0.0 | 4 |
| drought_ndvi_clim | 4 | 4 | 4 | 0.0 | 4 |
| earthquake_def | 6 | 6 | 6 | 0.0 | 6 |
| enso | 6 | 6 | 6 | 0.0 | 6 |
| flare | 7 | 7 | 7 | 0.0 | 8 |
| flood_opt | 6 | 5 | 6 | 0.4 | 6 |
| flood_precip_global | 8 | 7 | 8 | 0.6 | 8 |
| flood_water | 4 | 4 | 4 | 0.0 | 4 |
| geomagnetic | 6 | 5 | 6 | 0.5 | 7 |
| gpm_nt | 6 | 6 | 6 | 0.0 | 6 |
| green_tide | 2 | 2 | 2 | 0.0 | 6 |
| groundwater_grace | 4 | 4 | 4 | 0.0 | 4 |
| haze | 6 | 6 | 6 | 0.0 | 6 |
| heatwave_lst | 4 | 4 | 4 | 0.0 | 4 |
| hurricane_opt | 4 | 4 | 4 | 0.0 | 6 |
| hurricane_rain | 7 | 7 | 7 | 0.0 | 8 |
| iod | 6 | 5 | 6 | 0.4 | 6 |
| marine_heatwave | 4 | 4 | 4 | 0.0 | 4 |
| sanddust | 6 | 5 | 6 | 0.2 | 6 |
| sea_ice_amsr2 | 6 | 6 | 6 | 0.0 | 8 |
| sea_ice_s2_arctic | 4 | 4 | 4 | 0.0 | 4 |
| snow_fsc | 4 | 4 | 4 | 0.0 | 5 |
| snow_swe | 5 | 5 | 5 | 0.0 | 8 |
| snowstorm | 7 | 7 | 7 | 0.0 | 8 |
| uvai_dust | 8 | 8 | 8 | 0.0 | 8 |
| volcano_so2 | 5 | 5 | 5 | 0.0 | 8 |
| volcano_thermal | 4 | 4 | 4 | 0.0 | 4 |
| waterlogging_pct | 5 | 5 | 5 | 0.0 | 6 |
| wave | 4 | 4 | 4 | 0.0 | 8 |
| wildfire | 4 | 4 | 4 | 0.0 | 4 |
| wildfire_smoke | 7 | 7 | 7 | 0.0 | 8 |
| wind_gale | 4 | 4 | 4 | 0.0 | 6 |

共 35 元素；集成严格优于 deep/stack 的：0 个。
结论：网格权重集成没有带来质量增益（多数元素 tie，两个变差），
不替换现有 deep/stack 配置；pipeline 已支持 fusion.mode:[ensemble] 备用。