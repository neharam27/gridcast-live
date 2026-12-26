Errors in gCO2/kWh, as forecast minus outcome. Alarms are tuned on 2025.

## Choosing the alarm

Every limit gives one false alarm a year. Days until a lean that starts suddenly is noticed, on average over 1,000 simulated years (at most 90):

| Alarm | Limit | Lean of 5 | Lean of 10 | Lean of 20 |
|---|---:|---:|---:|---:|
| running total, allowance 5 | 122.2 | 57.8 | 22.6 | 8.3 |
| running total, allowance 2.5 | 190.3 | 52.5 | 22.6 | 10.0 |
| average of 28 days | 7.8 | 53.8 | 23.4 | 11.7 |
| average of 14 days | 12.1 | 61.8 | 25.1 | 9.2 |
| average of 7 days | 19.2 | 77.1 | 42.8 | 9.1 |

## Alarms from January 2025 to June 2026: running total, allowance 5

The alarm was on for 98 of 545 days.

| First day | Last day | Days | Forecasts were | Average error |
|---|---|---:|---|---:|
| 2025-01-14 | 2025-01-28 | 15 | too low | -9.9 |
| 2025-02-05 | 2025-03-01 | 25 | too low | -4.9 |
| 2025-06-29 | 2025-08-01 | 34 | too low | -6.6 |
| 2025-09-22 | 2025-09-27 | 6 | too high | +2.1 |
| 2025-12-24 | 2026-01-04 | 12 | too high | +7.9 |
| 2026-06-25 | 2026-06-30 | 6 | too low | -33.0 |

Forecasts by the alarm at the moment they were issued. These errors came afterwards. Ranges are scored from April 2025:

| Alarm when issued | Average error | Size of error | 80% range held | Forecasts |
|---|---:|---:|---:|---:|
| Too low | -5.3 | 16.5 | 79% | 29,904 |
| None | -0.8 | 16.1 | 81% | 172,512 |
| Too high | -3.6 | 19.0 | 73% | 6,912 |

## Correcting forecasts by their recent average error

Mean absolute error. The percentage is how much of the average error is removed.

| Correction | 2025 | Jan-Jun 2026 |
|---|---:|---:|
| none | 16.17 | 16.40 |
| always, 7 days, 50% | 15.90 | 16.29 |
| always, 7 days, 100% | 16.50 | 16.81 |
| always, 14 days, 50% | 16.00 | 16.50 |
| always, 14 days, 100% | 16.38 | 16.93 |
| always, 28 days, 50% | 16.06 | 16.46 |
| always, 28 days, 100% | 16.27 | 16.65 |
| alarm only, 7 days, 50% | 16.11 | 16.29 |
| alarm only, 7 days, 100% | 16.46 | 16.30 |
| alarm only, 14 days, 50% | 16.15 | 16.41 |
| alarm only, 14 days, 100% | 16.44 | 16.51 |
| alarm only, 28 days, 50% | 16.16 | 16.39 |
| alarm only, 28 days, 100% | 16.32 | 16.41 |

Lowest error in 2025: always, 7 days, 50%. From January to June 2026 it cut the error by 0.6% (-1.9 to 3.5), so it is not used.
