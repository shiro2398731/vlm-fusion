# 深度融合网络（三路嵌入）结果

| 元素 | deep val | stack val | baseline |
|---|--:|--:|--:|
| drought_grace | 100.0% | 100.0% | 100.0% |
| flood_opt | 100.0% | 97.6% | 100.0% |
| flood_water | 100.0% | 100.0% | 75.0% |
| gpm_nt | 100.0% | 100.0% | 50.0% |
| groundwater_grace | 100.0% | 100.0% | 100.0% |
| heatwave_lst | 100.0% | 100.0% | 75.0% |
| marine_heatwave | 100.0% | 99.5% | 100.0% |
| sea_ice_s2_arctic | 100.0% | 100.0% | 50.0% |
| uvai_dust | 100.0% | 99.0% | 62.5% |
| wildfire | 100.0% | 100.0% | 0.0% |
| enso | 99.5% | 98.2% | 100.0% |
| coastal_nt | 99.4% | 99.9% | 83.3% |
| drought_ndvi_clim | 99.2% | 100.0% | 100.0% |
| iod | 99.1% | 96.3% | 100.0% |
| coral_dhw | 96.6% | 97.7% | 83.3% |
| snowstorm | 96.5% | 95.5% | 87.5% |
| volcano_thermal | 96.0% | 97.3% | 75.0% |
| flood_precip_global | 95.3% | 93.8% | 25.0% |
| wildfire_smoke | 95.1% | 96.3% | 37.5% |
| geomagnetic | 94.3% | 91.4% | 57.1% |
| sea_ice_amsr2 | 93.9% | 94.7% | 37.5% |
| coastal_sla | 93.6% | 91.5% | 50.0% |
| sanddust | 93.3% | 91.7% | 66.7% |
| snow_swe | 93.3% | 92.0% | 37.5% |
| snow_fsc | 93.1% | 96.5% | 40.0% |
| earthquake_def | 91.7% | 92.6% | 66.7% |
| hurricane_rain | 90.3% | 91.7% | 25.0% |
| haze | 87.7% | 92.8% | 33.3% |
| volcano_so2 | 86.8% | 86.8% | 50.0% |
| hurricane_opt | 85.7% | 82.9% | 50.0% |
| flare | 84.5% | 87.7% | 25.0% |
| green_tide | 83.7% | 79.6% | 83.3% |
| wave | 78.6% | 75.0% | 25.0% |
| wind_gale | 78.2% | 83.3% | 50.0% |
| waterlogging_pct | 75.0% | 81.2% | 66.7% |

共 35 个元素训练了深度融合网络。
## deep 配置外部复核

日期干净 7 元素：flare 0/6→5/6、earthquake 4/6→6/6、wave 2/8→4/8、
groundwater 3/6→6/6；enso/iod/marine 持平（未启用 deep/stack）。
合计 4 升 3 平 0 降，无回退。
