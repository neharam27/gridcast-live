Issue times from 2025-02-01 to 2026-06-30, 197,760 forecast half-hours. Errors in gCO2/kWh.

| Model | MAE | RMSE | Bias | MAE cut vs hybrid (95% interval) |
|---|---:|---:|---:|---:|
| weighted | 14.7 | 19.2 | -0.8 | 12.2% (9.6 to 14.9) |
| average | 14.8 | 19.2 | -0.8 | 11.7% (9.3 to 14.2) |
| chronos | 15.6 | 20.6 | -0.4 | 6.7% (2.0 to 11.2) |
| hybrid | 16.8 | 21.6 | -1.2 | - |

MAE by hours ahead:

| Hours ahead | weighted | average | chronos | hybrid |
|---|---:|---:|---:|---:|
| 0-6 | 9.3 | 9.9 | 9.3 | 12.7 |
| 6-12 | 12.9 | 13.1 | 13.5 | 15.2 |
| 12-18 | 13.9 | 13.9 | 14.7 | 15.7 |
| 18-24 | 14.4 | 14.5 | 15.3 | 16.1 |
| 24-30 | 15.7 | 15.7 | 16.6 | 17.7 |
| 30-36 | 16.7 | 16.6 | 17.9 | 18.6 |
| 36-42 | 17.1 | 17.0 | 18.6 | 18.7 |
| 42-48 | 17.6 | 17.6 | 19.2 | 19.3 |

Ranges, from 2025-04-01:

| Method | Range | Held | Width | Interval score |
|---|---:|---:|---:|---:|
| combination, averaged ends | 80% | 81.9% | 49.1 | 66.1 |
| combination, past errors | 80% | 78.6% | 45.5 | 67.7 |
| chronos | 80% | 76.2% | 45.0 | 69.1 |
| hybrid | 80% | 79.5% | 53.2 | 76.9 |
| combination, averaged ends | 95% | 96.2% | 77.8 | 90.6 |
| chronos | 95% | 93.6% | 71.8 | 92.1 |
| combination, past errors | 95% | 94.2% | 72.7 | 95.8 |
| hybrid | 95% | 94.4% | 83.7 | 107.3 |

Decisions, by the rules set beforehand:

- Learned weights cut the plain average's error by 0.5% (0.2 to 0.9), so the weighted is used.
- It cuts the error of hybrid alone by 12.2% (9.6 to 14.9).
- It cuts the error of chronos alone by 5.9% (3.8 to 8.1).
- The combination is used.
- Ranges: combination, averaged ends.
