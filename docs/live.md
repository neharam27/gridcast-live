# Live forecasts and how they are scored

[Back to the overview](../README.md)

How the hourly forecasts are made, scored and shown.

## Live forecasts

After each hourly snapshot, `gridcast issue` forecasts the next 48 hours from that snapshot and commits the
result to the [`data` branch](https://github.com/neharam27/gridcast-live/tree/data/forecasts).

- **Proof of timing:** each forecast has its own commit, and covers only half-hours that had not started when
  it was made. The code never replaces one, and the branch history would show it if anything did.
- **The model** is a file in `models/`, named by the day it was trained, and every forecast records which
  one made it. `gridcast train` makes a new one from all outcomes known that day, including the holdout
  period. Live scores from December 2026 pointed to the low forecasts, but fixes were tested only on data from
  before the locked period.
- **Difference from the backtest:** models were tested on forecasts issued every six hours, but live ones are
  issued every hour, and with fresher weather forecasts. Live scores will show whether that matters.
- **Model changes:** `hybrid-2026-12-24` was used from the first forecast, and `hybrid-2026-12-25`, which knows
  about holidays, from 25 December 2026. `hybrid-2026-12-26` has the fix for low forecasts, and the weights of
  the combination were relearned for it. Changes are decided on the backtest, not on live scores. Earlier forecasts
  and their scores stay as they were.

### How live forecasts are scored

Current scores are on [the live page](https://neharam27.github.io/gridcast-live/). To compute them, run
`uv run --extra model gridcast --data DIR score` on a copy of the `data` branch.

These rules were committed on 25 December 2026, before any live score had been computed.

- **Same moment:** each forecast is compared with the NESO forecast saved in the same snapshot, on the
  half-hours both cover. Only the first forecast in each clock hour counts.
- **Same outcome:** both are measured against NESO's published reading. NESO revises readings slightly for a
  day or two, so scores use the latest one and freeze it 48 hours after the half-hour ends.
- **Measure:** mean absolute error, overall and by hours ahead. For the ranges, how often they held.
- **No early winner:** none is named until there are eight weeks of forecasts. After that, the difference is
  given with a 95% interval that resamples whole weeks.
- **Nothing is dropped:** misses stay in, including any caused by the holidays the first model did not know about.

### Chronos-3 and a combination on trial

From 26 December 2026, Chronos-3 small also forecasts every hour, from the same snapshot as the main model.
These rules were committed before any of its live forecasts were scored.

- **A trial, not a replacement:** the headline forecast stays the trained hybrid. Forecasts already issued are
  never swapped between models.
- **Same half-hours:** Chronos-3, the hybrid and NESO are compared only where all three have a forecast, using
  the scoring rules above. Eight weeks are needed here too before naming a winner.
- **Why the small version:** the job runs on GitHub's free machines, which have no graphics card. Its backtest
  error was 3.4% higher than the base version's. The exact version that was backtested is used.
- **History:** it reads six weeks, more than the live log holds so far. Older days come from the sources'
  archives and are downloaded once.
- **Kept apart:** it runs as a separate job and saves to `challengers/`, so a fault cannot stop the main forecast.

**The combination** is issued straight after Chronos-3, from the two forecasts just saved. It uses the weights in
[`models/combination.json`](../models/combination.json), learned before July 2026. Once it has forecasts to score, all
four are compared only on half-hours that all four cover.

### Self-adjusting ranges on trial

From 26 December 2026, each main forecast is also saved with ranges that adjust at 0.05 a day. These rules were
committed before any of them was issued.

- **Only the ranges differ.** The forecast is the same, and the headline keeps the fixed ranges.
- **Same half-hours:** both kinds are compared on how often they held, their width and their interval score. Eight
  weeks are needed before naming a winner, as elsewhere.
- **Nothing hidden is remembered.** Each run works out the adjustment again from the ranges already issued and the
  first published reading of each half-hour, so anyone can repeat it from the `data` branch.
- **It starts from the fixed ranges** and learns only from its own forecasts, so the two will differ little at first.

## Dashboard and status page

`gridcast report --out site` writes two self-contained pages, which the hourly workflow rebuilds and publishes with
GitHub Pages:

- **[Dashboard](https://neharam27.github.io/gridcast-live/):** the next 48 hours with the cleanest three hours of
  the next 24, what was forecast 6, 24 or 42 hours before each recent half-hour beside what happened, live
  scores, a car-charging planner, the drift alarm and the trials. Times are UK time.
- **[Data status](https://neharam27.github.io/gridcast-live/status.html):** how old the last snapshot is, which hours
  were missed, how fresh each feed was and any problems found. Times are UTC.

The snapshot's age is worked out in the reader's browser, so a stopped collector shows up instead of leaving an old
page that looks healthy. Looking back, each half-hour uses the last scored forecast issued at least that long before it.
Nothing is redrawn with a newer model.

## Automation

`collect.yml` is scheduled hourly and commits snapshots to a separate `data` branch as `github-actions[bot]`,
so `main` holds only human work. GitHub may delay or skip scheduled runs,
so it tries three times an hour and stops early if the last snapshot is under 50 minutes old. Any gaps
are left as gaps. In its first day that timer ran
only about every five hours, so since 24 December 2026 an outside timer also starts the workflow each hour.
