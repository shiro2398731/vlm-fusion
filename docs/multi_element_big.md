# 扩训版（20/class ×2 轮）联合 LoRA 评估

| 元素 | big 开 | big 关 | n | 旧开 | baseline |
|---|--:|--:|--:|--:|--:|
| uvai_dust | 8 | 5 | 8 | 8 | 62.5 |
| snowstorm | 7 | 4 | 8 | 7 | 87.5 |
| wildfire_smoke | 7 | 1 | 8 | 7 | 37.5 |
| coastal_nt | 6 | 3 | 6 | 6 | 83.3 |
| coastal_sla | 6 | 4 | 8 | 6 | 50.0 |
| coral_dhw | 6 | 4 | 6 | 6 | 83.3 |
| enso | 6 | 6 | 6 | 6 | 100.0 |
| flood_opt | 6 | 3 | 6 | 6 | 100.0 |
| geomagnetic | 6 | 2 | 7 | 6 | 57.1 |
| gpm_nt | 6 | 3 | 6 | 6 | 50.0 |
| iod | 6 | 6 | 6 | 6 | 100.0 |
| sanddust | 6 | 2 | 6 | 6 | 66.7 |
| sea_ice_amsr2 | 6 | 2 | 8 | 6 | 37.5 |
| snow_swe | 5 | 5 | 8 | 5 | 37.5 |
| waterlogging_pct | 5 | 2 | 6 | 5 | 66.7 |
| flood_water | 4 | 2 | 4 | 4 | 75.0 |
| groundwater_grace | 4 | 2 | 4 | 4 | 100.0 |
| haze | 4 | 2 | 6 | 4 | 33.3 |
| heatwave_lst | 4 | 2 | 4 | 4 | 75.0 |
| hurricane_rain | 4 | 2 | 8 | 4 | 25.0 |
| marine_heatwave | 4 | 2 | 4 | 4 | 100.0 |
| sea_ice_s2_arctic | 4 | 2 | 4 | 4 | 50.0 |
| snow_fsc | 4 | 2 | 5 | 4 | 40.0 |
| volcano_thermal | 4 | 4 | 4 | 4 | 75.0 |
| wave | 4 | 2 | 8 | 4 | 25.0 |
| wind_gale | 4 | 2 | 6 | 4 | 50.0 |
| drought_ndvi_clim | 3 | 2 | 4 | 4 | 100.0 |
| flare | 2 | 0 | 8 | 2 | 25.0 |
| flood_precip_global | 2 | 2 | 8 | 2 | 25.0 |
| green_tide | 2 | 3 | 6 | 3 | 83.3 |
| drought_grace | 0 | 0 | 4 | 4 | 100.0 |
| earthquake_def | 0 | 0 | 6 | 6 | 66.7 |
| hurricane_opt | 0 | 1 | 6 | 4 | 50.0 |
| volcano_so2 | 0 | 0 | 8 | 5 | 50.0 |
| wildfire | 0 | 0 | 4 | 0 | 0.0 |

big: 开>关 24/35；开≥baseline 29/35
与旧 adapter 比：big 更好 0，旧更好 6