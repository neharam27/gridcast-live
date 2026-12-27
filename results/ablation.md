The hybrid retrained without each group of inputs, issue times from 2025-01-01 to 2026-06-30. Errors in gCO2/kWh. Groups overlap, so the rises do not add up.

| Without | MAE | Rise in error (95% interval) | Bias | MAE 0-6 h | MAE 42-48 h |
|---|---:|---:|---:|---:|---:|
| nothing (the full model) | 16.24 | - | -1.6 | 12.5 | 18.6 |
| all wind information | 32.43 | +99.6% (+88.4 to +111.5) | -1.0 | 17.6 | 40.7 |
| everything from Open-Meteo | 19.85 | +22.2% (+17.9 to +27.1) | -2.5 | 13.4 | 25.5 |
| everything from Elexon | 19.02 | +17.1% (+12.7 to +21.6) | -4.2 | 14.6 | 20.1 |
| calendar and clock | 18.88 | +16.2% (+11.9 to +20.7) | +0.5 | 13.9 | 23.2 |
| wind speed | 18.26 | +12.4% (+9.6 to +15.5) | -2.4 | 13.0 | 23.1 |
| generation now | 18.25 | +12.4% (+7.7 to +17.1) | -6.5 | 14.1 | 20.2 |
| sunshine | 17.75 | +9.3% (+7.3 to +11.3) | -1.6 | 13.0 | 20.7 |
| wind power forecast | 17.49 | +7.6% (+5.6 to +9.8) | +0.1 | 13.3 | 19.4 |
| demand forecast | 16.72 | +2.9% (+2.1 to +3.8) | -1.6 | 13.2 | 18.5 |
| temperature | 16.58 | +2.1% (+0.0 to +4.3) | -1.5 | 12.7 | 19.0 |
| recent carbon readings | 16.48 | +1.5% (+0.6 to +2.3) | -2.2 | 13.0 | 18.6 |

Clearly helps: recent carbon readings, generation now, demand forecast, wind power forecast, wind speed, sunshine, temperature, calendar and clock, all wind information, everything from Open-Meteo, everything from Elexon.

Not clear: none.

Lowest error in 2025: the full model, so nothing is dropped.
