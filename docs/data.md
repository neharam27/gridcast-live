# Data, streaming and checks

[Back to the overview](../README.md)

Where the data comes from, how it is kept honest, and what is wrong with it.

## No future information

Every value carries two times: `valid_at` (what it describes) and `known_at` (when it could first
have been used). Backtests read through `as_of(data, when)`, which hides anything not yet known.
`known_at_kind` records how that time was established:

- `observed`: this project fetched the value at that time
- `published`: the provider's own timestamp
- `assumed`: inferred by rule, for backfilled history only. NESO actuals are assumed available
  30 minutes after the period ends; an Open-Meteo "previous day N" value N x 24 hours beforehand.

NESO's API does not say when its historical forecasts were issued. They are therefore not used, and
the benchmark comparison covers only forecasts logged live by this project.

## Model-ready table

`gridcast features --start 2024-03-08 --end 2026-12-22` builds one row per issue time and half-hour
ahead: 96 steps (48 hours) for forecasts issued at 00:00, 06:00, 12:00 and 18:00 UTC. History and live
snapshots go through the same code.

| Inputs | As known at the issue time |
|---|---|
| Recent carbon | Last value and its age, 24-hour mean, same time on the latest known day and a week ago |
| Generation now | Wind, gas, nuclear, biomass, coal and net imports |
| Forecasts | National demand, wind output, and wind speed, sunshine and temperature at nine sites |
| Calendar | British local time, weekday, month, [bank holidays](https://www.gov.uk/bank-holidays) and the Christmas period |

- **Leakage test:** the inputs must be identical when every value published after the issue time is
  deleted. It passes on synthetic data in CI, and passed for 80 random issue times on the real history.
- **Outcomes carry a time too.** `training_rows(table, when)` keeps only rows whose outcome was already
  known at `when`.
- **History is harder than live for weather.** Archived forecasts are 24 or 48 hours old, while live ones
  are fresh, so backtests should slightly understate live accuracy at short range.

## Streaming

```
sources (polled) --> publish --+
                               +--> Redpanda --> consume --> DuckDB (observations, rejected, offsets)
stored history ----> replay ---+
```

- **Each observation is stored exactly once.** Rows and stream offsets commit in one DuckDB
  transaction, and the primary key absorbs repeats. A test kills the consumer mid-write three times,
  then checks that every row is there once.
- **History and live data share one path.** `replay` sends stored rows in the order they became known,
  so backtests can run on the same code as live forecasts.
- **Bad messages are kept, not dropped.** Anything that fails validation goes to `rejected` with a
  reason, including any row whose `known_at` is later than its `collected_at`.
- **Only changes are streamed.** Repeated polls of an unchanged value are filtered out; `as_of` gives
  the same answer either way.

The sources are polled (Elexon and NESO every 5 minutes, weather hourly), not pushed. DuckDB allows one writing process, so stop `consume` before opening the database elsewhere.

## Known gaps

Checked over 1 January 2024 to 21 December 2026:

- NESO actuals: 183 of 52,128 half-hours are missing at the source, including all of 20 and 21
  December 2026. One reading of 0 (6 August 2026, 11:00 UTC) looks wrong.
- Elexon generation by fuel has no missing rows, but 47 half-hours are unusable (see below).
- Archived 100 m wind forecasts are incomplete until 07 March 2024, so training should start after that.
- 61 demand values in four forecasts issued on 17 and 18 December 2026 read 0.
- Demand forecasts reach only 18 to 48 hours ahead, depending on the time of issue. They are missing from
  35% of the table's rows, almost all beyond 18 hours. This is what a live forecast faces too.

Gaps are kept as gaps. Filling or excluding them is a modelling choice, to be made explicitly.

## Data checks

`gridcast check --start 2024-01-01 --end 2026-12-22` reproduces the figures above. `quality.clean`
removes bad readings before modelling.

The most damaging fault is in Elexon's generation feed. In 19 half-hours every fuel reads zero, which
is easy to spot. In another 28, real five-minute readings were averaged with missing ones, leaving
values that look plausible but are between 16% and 91% of the previous total. The check compares each period with the
last good one, and flags it if total generation collapses or if nuclear, biomass, wind and gas all
fall together, which unrelated power stations do not do.

The checks use only current and earlier readings, so a backtest is cleaned exactly as live data would
be. They are not perfect: 22 January 2024 16:30 looks like the same fault but is not caught.

After each hourly snapshot, `check --live` tests freshness, completeness and values. Problems appear as
warnings on the workflow run. The run fails only if a source could not be saved, or if the operator's
forecast is missing, since that cannot be downloaded later. NESO sometimes publishes a shorter forecast
than usual, as on 24 December 2026; that is a warning.
