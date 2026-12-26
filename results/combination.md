Issue times from 2025-02-01 to 2026-06-30, 197,760 forecast half-hours. Errors in gCO2/kWh.

| Model | MAE | RMSE | Bias | MAE cut vs hybrid (95% interval) |
|---|---:|---:|---:|---:|
| weighted | 14.4 | 18.9 | -0.7 | 10.1% (7.6 to 12.5) |
| average | 14.4 | 18.9 | -0.7 | 9.7% (7.3 to 12.2) |
| chronos | 15.6 | 20.6 | -0.4 | 2.3% (-2.6 to 7.1) |
| hybrid | 16.0 | 21.0 | -1.0 | - |

MAE by hours ahead:

| Hours ahead | weighted | average | chronos | hybrid |
|---|---:|---:|---:|---:|
| 0-6 | 9.3 | 9.8 | 9.3 | 12.3 |
| 6-12 | 12.7 | 12.8 | 13.5 | 14.6 |
| 12-18 | 13.6 | 13.7 | 14.7 | 15.1 |
| 18-24 | 14.1 | 14.1 | 15.3 | 15.5 |
| 24-30 | 15.3 | 15.3 | 16.6 | 16.9 |
| 30-36 | 16.3 | 16.2 | 17.9 | 17.6 |
| 36-42 | 16.6 | 16.6 | 18.6 | 17.8 |
| 42-48 | 17.1 | 17.1 | 19.2 | 18.2 |

Ranges, from 2025-04-01:

| Method | Range | Held | Width | Interval score |
|---|---:|---:|---:|---:|
| combination, averaged ends | 80% | 82.4% | 48.3 | 65.0 |
| combination, past errors | 80% | 78.8% | 44.5 | 67.1 |
| chronos | 80% | 76.2% | 45.0 | 69.1 |
| hybrid | 80% | 80.4% | 51.6 | 75.1 |
| combination, averaged ends | 95% | 96.5% | 78.1 | 90.5 |
| chronos | 95% | 93.6% | 71.8 | 92.1 |
| combination, past errors | 95% | 94.2% | 72.3 | 96.1 |
| hybrid | 95% | 94.9% | 84.5 | 107.5 |

Decisions, by the rules set beforehand:

- Learned weights cut the plain average's error by 0.4% (0.1 to 0.6), so the weighted is used.
- It cuts the error of hybrid alone by 10.1% (7.6 to 12.5).
- It cuts the error of chronos alone by 8.0% (5.4 to 10.4).
- The combination is used.
- Ranges: combination, averaged ends.
