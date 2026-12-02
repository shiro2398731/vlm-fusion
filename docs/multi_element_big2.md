# 大训练（50/class ×1 轮，lr1e-4）联合 LoRA 评估

| 元素 | big2 开 | big2 关 | n | 旧开 | baseline |
|---|--:|--:|--:|--:|--:|
| uvai_dust | 8 | 4 | 8 | 8 | 62.5 |
| snowstorm | 7 | 5 | 8 | 7 | 87.5 |
| wildfire_smoke | 7 | 3 | 8 | 7 | 37.5 |
| coastal_nt | 6 | 5 | 6 | 6 | 83.3 |
| coastal_sla | 6 | 3 | 8 | 6 | 50.0 |
| coral_dhw | 6 | 4 | 6 | 6 | 83.3 |
| earthquake_def | 6 | 2 | 6 | 6 | 66.7 |
| enso | 6 | 6 | 6 | 6 | 100.0 |
| flood_opt | 6 | 3 | 6 | 6 | 100.0 |
| geomagnetic | 6 | 4 | 7 | 6 | 57.1 |
| gpm_nt | 6 | 3 | 6 | 6 | 50.0 |
| iod | 6 | 6 | 6 | 6 | 100.0 |
| sanddust | 6 | 3 | 6 | 6 | 66.7 |
| sea_ice_amsr2 | 6 | 4 | 8 | 6 | 37.5 |
| snow_swe | 5 | 2 | 8 | 5 | 37.5 |
| volcano_so2 | 5 | 2 | 8 | 5 | 50.0 |
| waterlogging_pct | 5 | 3 | 6 | 5 | 66.7 |
| bloom_chla | 4 | 4 | 6 | - | 66.7 |
| drought_grace | 4 | 2 | 4 | 4 | 100.0 |
| drought_ndvi_clim | 4 | 2 | 4 | 4 | 100.0 |
| flood_water | 4 | 3 | 4 | 4 | 75.0 |
| groundwater_grace | 4 | 1 | 4 | 4 | 100.0 |
| haze | 4 | 2 | 6 | 4 | 33.3 |
| heatwave_lst | 4 | 2 | 4 | 4 | 75.0 |
| hurricane_opt | 4 | 3 | 6 | 4 | 50.0 |
| hurricane_rain | 4 | 2 | 8 | 4 | 25.0 |
| marine_heatwave | 4 | 2 | 4 | 4 | 100.0 |
| sea_ice_s2_arctic | 4 | 3 | 4 | 4 | 50.0 |
| snow_fsc | 4 | 3 | 5 | 4 | 40.0 |
| volcano_thermal | 4 | 2 | 4 | 4 | 75.0 |
| wave | 4 | 2 | 8 | 4 | 25.0 |
| wind_gale | 4 | 2 | 6 | 4 | 50.0 |
| flare | 2 | 0 | 8 | 2 | 25.0 |
| flood_precip_global | 2 | 2 | 8 | 2 | 25.0 |
| green_tide | 2 | 2 | 6 | 3 | 83.3 |
| wildfire | 0 | 0 | 4 | 0 | 0.0 |

big2: 开>关 30/36；开≥baseline 35/36
与旧 adapter 比：big2 更好 0，旧更好 1