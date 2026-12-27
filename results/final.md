The rules in `src/gridcast/final.py` were committed before this was run. Figures are cuts in error, weekly gap or carbon with 95% intervals, or the share of the time a range held. Earlier figures are for issue times until 2026-06-30.

| Question | Final test | Earlier | Answer |
|---|---:|---:|---|
| **Does the combination beat the hybrid?** | 14.2% (9.4 to 19.2) | 10.1% (7.6 to 12.5) | yes |
| Does the combination beat Chronos-3 small? | 7.4% (2.8 to 11.4) | 8.0% (5.4 to 10.4) | yes |
| Does the hybrid beat LightGBM alone? | 8.6% (4.3 to 13.2) | 7.4% (5.2 to 9.6) | yes |
| Does the hybrid beat the same time on the latest known day? | 56.4% (49.6 to 61.7) | 63.1% (60.5 to 65.6) | yes |
| Did the hybrid's 80% range hold 75% to 85% of the time? | 74.8% | 80.4% | no |
| Did the combination's 80% range hold 75% to 85% of the time? | 79.6% | 82.4% | yes |
| Do self-adjusting ranges (0.05 a day) have a smaller weekly gap? | 22.8% (-21.1 to 53.8) | 22.0% (6.8 to 34.9) | not clearly |
| Charging overnight, 4 hours: does GridCast beat the timer? | 0.9% (-0.2 to 2.0) | 1.2% (0.8 to 1.7) | not clearly |
| Charging within a day and a half: does GridCast beat the timer? | 22.7% (17.3 to 28.1) | 26.0% (23.1 to 28.7) | yes |

## Forecasts

Issue times from 2026-07-01 to 2026-12-19, 65,252 forecast half-hours. Errors in gCO2/kWh.

| Model | MAE | RMSE | Bias | MAE cut vs hybrid (95% interval) |
|---|---:|---:|---:|---:|
| combination | 15.7 | 20.5 | -1.9 | 14.2% (9.4 to 19.2) |
| chronos | 16.9 | 22.5 | -1.8 | 7.4% (-1.5 to 16.2) |
| hybrid | 18.3 | 23.6 | -2.3 | - |
| lightgbm | 20.0 | 25.6 | -3.9 | -9.4% (-15.2 to -4.5) |
| linear | 21.5 | 27.3 | -3.6 | -17.7% (-27.1 to -9.1) |
| same time | 41.9 | 55.0 | +1.0 | -129.4% (-161.0 to -98.5) |

MAE by hours ahead:

| Hours ahead | combination | chronos | hybrid | lightgbm | linear | same time |
|---|---:|---:|---:|---:|---:|---:|
| 0-6 | 9.5 | 9.5 | 14.2 | 17.5 | 15.6 | 37.9 |
| 6-12 | 13.8 | 14.3 | 17.0 | 18.4 | 19.9 | 38.0 |
| 12-18 | 14.8 | 15.8 | 17.4 | 18.8 | 20.6 | 38.0 |
| 18-24 | 15.1 | 16.3 | 17.2 | 18.8 | 20.5 | 38.7 |
| 24-30 | 16.5 | 17.8 | 19.2 | 20.1 | 23.1 | 45.7 |
| 30-36 | 17.9 | 19.7 | 20.2 | 21.3 | 23.8 | 45.6 |
| 36-42 | 18.5 | 20.7 | 20.4 | 22.2 | 24.0 | 45.5 |
| 42-48 | 19.2 | 21.3 | 20.5 | 22.7 | 24.2 | 45.7 |

MAE by month:

| Month | same time | linear | lightgbm | hybrid | chronos | combination |
|---|---:|---:|---:|---:|---:|---:|
| 2026-07 | 40.0 | 20.7 | 19.8 | 18.7 | 15.5 | 15.1 |
| 2026-08 | 38.9 | 19.9 | 18.0 | 16.7 | 17.9 | 15.9 |
| 2026-09 | 45.9 | 20.6 | 16.5 | 16.4 | 16.9 | 15.0 |
| 2026-10 | 44.4 | 23.8 | 19.3 | 17.6 | 16.8 | 15.5 |
| 2026-11 | 36.9 | 20.8 | 22.7 | 18.8 | 17.0 | 15.4 |
| 2026-12 | 47.7 | 24.3 | 26.4 | 23.8 | 17.7 | 17.9 |

## Ranges

| Method | Range | Held | Width | Interval score |
|---|---:|---:|---:|---:|
| combination, averaged ends | 80% | 79.6% | 50.4 | 71.4 |
| chronos | 80% | 75.9% | 48.7 | 76.4 |
| hybrid | 80% | 74.8% | 52.2 | 84.1 |
| combination, averaged ends | 95% | 95.5% | 81.8 | 96.1 |
| chronos | 95% | 92.6% | 78.1 | 105.3 |
| hybrid | 95% | 93.2% | 85.6 | 116.4 |
| hybrid, self-adjusting (aci 0.05) | 80% | 80.2% | 58.3 | 82.6 |
| hybrid, self-adjusting (aci 0.05) | 95% | 94.6% | 91.0 | 116.9 |

## Charging

Charging an electric car, 2026-07-01 to 2026-12-19. Average carbon intensity of the hours used, in gCO2/kWh. Cuts are in total carbon, with 95% intervals.

### Overnight, 4 hours (170 days)

| Plan | gCO2/kWh | Cut vs right away | Cut vs timer |
|---|---:|---:|---:|
| right away | 158.2 | - | -25.2% (-33.6 to -18.3) |
| timer | 126.3 | 20.1% (15.4 to 25.2) | - |
| GridCast, one block | 125.4 | 20.7% (16.2 to 25.5) | 0.8% (-0.2 to 1.6) |
| GridCast | 125.2 | 20.9% (16.5 to 25.5) | 0.9% (-0.2 to 2.0) |
| combination | 124.3 | 21.4% (16.9 to 26.0) | 1.6% (0.7 to 2.5) |
| best possible | 120.5 | 23.8% (19.4 to 28.4) | 4.6% (3.6 to 5.6) |

GridCast got 88% of the greatest possible cut. It was cleaner than the timer on 52% of days and dirtier on 47%.

### Overnight, 8 hours (170 days)

| Plan | gCO2/kWh | Cut vs right away | Cut vs timer |
|---|---:|---:|---:|
| right away | 146.0 | - | -11.5% (-15.1 to -8.4) |
| timer | 131.0 | 10.3% (7.7 to 13.1) | - |
| GridCast, one block | 128.9 | 11.7% (9.0 to 14.5) | 1.6% (1.0 to 2.1) |
| GridCast | 128.6 | 11.9% (9.4 to 14.6) | 1.8% (1.2 to 2.5) |
| combination | 128.4 | 12.0% (9.5 to 14.7) | 1.9% (1.3 to 2.6) |
| best possible | 126.9 | 13.1% (10.6 to 15.7) | 3.1% (2.5 to 3.7) |

GridCast got 91% of the greatest possible cut. It was cleaner than the timer on 62% of days and dirtier on 18%.

### Daytime, 4 hours (170 days)

| Plan | gCO2/kWh | Cut vs right away | Cut vs timer |
|---|---:|---:|---:|
| right away | 115.9 | - | -9.1% (-12.9 to -5.7) |
| timer | 106.3 | 8.3% (5.4 to 11.4) | - |
| GridCast, one block | 105.2 | 9.3% (6.7 to 12.1) | 1.0% (0.3 to 1.8) |
| GridCast | 105.4 | 9.1% (6.6 to 11.9) | 0.8% (0.1 to 1.5) |
| combination | 104.7 | 9.7% (7.1 to 12.6) | 1.5% (0.8 to 2.2) |
| best possible | 103.7 | 10.5% (7.9 to 13.5) | 2.4% (1.8 to 3.1) |

GridCast got 86% of the greatest possible cut. It was cleaner than the timer on 48% of days and dirtier on 45%.

### A day and a half, 4 hours (167 days)

| Plan | gCO2/kWh | Cut vs right away | Cut vs timer |
|---|---:|---:|---:|
| right away | 158.8 | - | -37.0% (-49.5 to -25.9) |
| timer | 115.9 | 27.0% (20.6 to 33.1) | - |
| GridCast, one block | 89.9 | 43.4% (37.0 to 49.2) | 22.5% (17.1 to 27.7) |
| GridCast | 89.6 | 43.6% (36.9 to 49.6) | 22.7% (17.3 to 28.1) |
| combination | 88.7 | 44.1% (37.5 to 50.1) | 23.5% (18.2 to 28.8) |
| best possible | 84.2 | 46.9% (40.7 to 52.7) | 27.3% (22.5 to 32.1) |

GridCast got 93% of the greatest possible cut. It was cleaner than the timer on 85% of days and dirtier on 14%.

Main case: GridCast cut carbon by 20.9% (16.5 to 25.5) against charging right away, or 0.92 kg a night at 7 kW. Against the timer the cut was 0.9% (-0.2 to 2.0), so it does not clearly beat the timer.
