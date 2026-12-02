# joint vs deep（可选配置依据）

| 元素 | joint | deep val | 差 | 入可选配置 |
|---|--:|--:|--:|:--:|
| waterlogging_pct | 83.3% | 75.0% | +8.3 | 是 |
| earthquake_def | 100.0% | 91.7% | +8.3 | 是 |
| sanddust | 100.0% | 93.3% | +6.7 | 是 |
| volcano_thermal | 100.0% | 96.0% | +4.0 | 是 |
| coral_dhw | 100.0% | 96.6% | +3.4 | 是 |
| iod | 100.0% | 99.1% | +0.9 | 是 |
| drought_ndvi_clim | 100.0% | 99.2% | +0.8 | 是 |
| coastal_nt | 100.0% | 99.4% | +0.6 | 是 |
| enso | 100.0% | 99.5% | +0.5 | 是 |
| drought_grace | 100.0% | 100.0% | +0.0 | 是 |
| flood_opt | 100.0% | 100.0% | +0.0 | 是 |
| flood_water | 100.0% | 100.0% | +0.0 | 是 |
| gpm_nt | 100.0% | 100.0% | +0.0 | 是 |
| groundwater_grace | 100.0% | 100.0% | +0.0 | 是 |
| heatwave_lst | 100.0% | 100.0% | +0.0 | 是 |
| marine_heatwave | 100.0% | 100.0% | +0.0 | 是 |
| sea_ice_s2_arctic | 100.0% | 100.0% | +0.0 | 是 |
| uvai_dust | 100.0% | 100.0% | +0.0 | 是 |
| wildfire_smoke | 87.5% | 95.1% | -7.6 | 否 |
| geomagnetic | 85.7% | 94.3% | -8.6 | 否 |
| snowstorm | 87.5% | 96.5% | -9.0 | 否 |
| wind_gale | 66.7% | 78.2% | -11.5 | 否 |
| snow_fsc | 80.0% | 93.1% | -13.1 | 否 |
| coastal_sla | 75.0% | 93.6% | -18.6 | 否 |
| sea_ice_amsr2 | 75.0% | 93.9% | -18.9 | 否 |
| hurricane_opt | 66.7% | 85.7% | -19.0 | 否 |
| haze | 66.7% | 87.7% | -21.0 | 否 |
| volcano_so2 | 62.5% | 86.8% | -24.3 | 否 |
| wave | 50.0% | 78.6% | -28.6 | 否 |
| snow_swe | 62.5% | 93.3% | -30.8 | 否 |
| green_tide | 50.0% | 83.7% | -33.7 | 否 |
| hurricane_rain | 50.0% | 90.3% | -40.3 | 否 |
| flare | 25.0% | 84.5% | -59.5 | 否 |
| flood_precip_global | 25.0% | 95.3% | -70.3 | 否 |
| wildfire | 0.0% | 100.0% | -100.0 | 否 |

joint 不低于 deep-1.0 的元素写入 fusion_joint.yaml（共 18 个）。