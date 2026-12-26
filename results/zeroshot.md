Zero-shot: these pretrained models were given recent history but never trained on this problem. The trained hybrid is the project's own model.

Issue times from 2025-02-01 to 2026-06-30, 197,760 forecast half-hours. Errors in gCO2/kWh.

| Model | MAE | RMSE | Bias | MAE cut vs trained hybrid (95% interval) |
|---|---:|---:|---:|---:|
| chronos-3-base | 15.1 | 20.0 | -0.5 | 5.5% (0.9 to 9.9) |
| chronos-3-small | 15.6 | 20.6 | -0.4 | 2.3% (-2.6 to 7.1) |
| trained hybrid | 16.0 | 21.0 | -1.0 | - |
| chronos-2 | 17.7 | 23.1 | +0.9 | -10.7% (-16.8 to -4.7) |
| chronos-3-base, carbon only | 32.1 | 41.8 | -3.2 | -100.4% (-113.2 to -88.2) |
| chronos-3-small, carbon only | 32.4 | 42.1 | -3.1 | -102.2% (-115.2 to -89.5) |
| chronos-2, carbon only | 33.3 | 43.0 | -3.4 | -107.9% (-121.2 to -95.1) |

MAE by hours ahead:

| Hours ahead | chronos-3-base | chronos-3-small | trained hybrid | chronos-2 | chronos-3-base, carbon only | chronos-3-small, carbon only | chronos-2, carbon only |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-6 | 9.1 | 9.3 | 12.3 | 10.3 | 13.1 | 13.2 | 13.9 |
| 6-12 | 13.1 | 13.5 | 14.6 | 15.4 | 24.7 | 25.1 | 26.2 |
| 12-18 | 14.3 | 14.7 | 15.1 | 16.8 | 30.5 | 30.7 | 31.8 |
| 18-24 | 14.9 | 15.3 | 15.5 | 17.4 | 34.1 | 34.3 | 35.2 |
| 24-30 | 16.1 | 16.6 | 16.9 | 18.9 | 36.6 | 36.9 | 37.9 |
| 30-36 | 17.2 | 17.9 | 17.6 | 20.2 | 38.5 | 38.9 | 39.8 |
| 36-42 | 17.8 | 18.6 | 17.8 | 21.0 | 39.3 | 39.7 | 40.5 |
| 42-48 | 18.5 | 19.2 | 18.2 | 21.7 | 39.7 | 40.0 | 40.8 |

Ranges, from 2025-04-01:

| Model | Range | Held | Width | Interval score |
|---|---:|---:|---:|---:|
| chronos-3-base | 80% | 75.7% | 42.7 | 67.0 |
| chronos-3-small | 80% | 76.2% | 45.0 | 69.1 |
| trained hybrid | 80% | 80.4% | 51.6 | 75.1 |
| chronos-2 | 80% | 73.9% | 49.3 | 78.4 |
| chronos-3-base, carbon only | 80% | 81.0% | 99.7 | 128.8 |
| chronos-3-small, carbon only | 80% | 81.3% | 101.1 | 130.5 |
| chronos-2, carbon only | 80% | 75.1% | 94.1 | 136.1 |
| chronos-3-base | 95% | 93.0% | 67.3 | 89.7 |
| chronos-3-small | 95% | 93.6% | 71.8 | 92.1 |
| chronos-2 | 95% | 94.4% | 84.7 | 105.0 |
| trained hybrid | 95% | 94.9% | 84.5 | 107.5 |
| chronos-3-base, carbon only | 95% | 96.8% | 150.4 | 164.6 |
| chronos-3-small, carbon only | 95% | 97.0% | 153.9 | 168.0 |
| chronos-2, carbon only | 95% | 95.2% | 146.4 | 171.4 |
