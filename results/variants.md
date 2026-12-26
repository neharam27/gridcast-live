Fixes for forecasts that are impossibly low. Errors in gCO2/kWh.

| Model | MAE 2025 | MAE Jan-Jun 2026 | RMSE | Forecasts under 40 | Their bias |
|---|---:|---:|---:|---:|---:|
| trees see line | 16.17 | 16.39 | 21.29 | 1,783 | -9.5 |
| log line, trees see it | 16.37 | 16.47 | 21.52 | 1,673 | -5.9 |
| floor | 16.75 | 16.96 | 21.72 | 5,140 | -12.4 |
| hybrid | 16.87 | 17.15 | 21.86 | 5,140 | -18.9 |
| log line | 17.56 | 17.17 | 22.69 | 2,175 | -9.0 |

Lowest error in 2025: trees see line. From January to June 2026 it cut the hybrid's error by 4.4% (2.0 to 7.3), so it replaces the hybrid.
