# GridCast Live

Live 48-hour carbon-intensity forecasts for the Great Britain power grid, issued before
the outcome is known and scored in public against the grid operator's own forecast.

> **Status:** forecasts are issued every hour, before the outcome is known, and saved publicly. They are
> scored against NESO as readings arrive, though it is too early to name a winner. Backtest results are below.
>
> **[See the latest forecast and data status](https://neharam27.github.io/gridcast-live/)**

## Question

Nicolaysen (2026), [*Zero-shot time-series foundation models against the Khepri v1.5 baselines
for 96-hour carbon-intensity forecasts*](https://arxiv.org/abs/2611.02895), found that pretrained
forecasting models beat statistical baselines on nine Nordic bidding zones. That study was
retrospective, used no covariates, and its 14-day post-release holdout was inconclusive.

This project asks whether the finding holds **prospectively**, in a different grid, once weather
and operator forecasts are added, and whether locally adaptive conformal intervals
([Sanchela & Anand, 2026](https://arxiv.org/abs/2611.37953)) stay calibrated through sudden shifts.

## Data

| Source | Used for |
|---|---|
| [NESO Carbon Intensity API](https://carbonintensity.org.uk/) | Target, and the official forecast used as a benchmark |
| [Elexon Insights](https://bmrs.elexon.co.uk/) | Generation by fuel; wind and demand forecasts |
| [Open-Meteo](https://open-meteo.com/) | Weather forecasts at nine sites, live and archived by lead time |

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
| Calendar | British local time, weekday and month |

- **Leakage test:** the inputs must be identical when every value published after the issue time is
  deleted. It passes on synthetic data in CI, and passed for 80 random issue times on the real history.
- **Outcomes carry a time too.** `training_rows(table, when)` keeps only rows whose outcome was already
  known at `when`.
- **History is harder than live for weather.** Archived forecasts are 24 or 48 hours old, while live ones
  are fresh, so backtests should slightly understate live accuracy at short range.

## Backtest results

Mean absolute error in gCO2/kWh, January 2025 to June 2026, 48 hours ahead
([full table](results/backtest.md)):

| Model | All | 0-6 h | 42-48 h |
|---|---:|---:|---:|
| **Hybrid: linear, with LightGBM correcting its errors** | **17.3** | **12.9** | **20.2** |
| LightGBM alone | 18.7 | 16.4 | 21.3 |
| Linear (ridge) | 19.9 | 13.9 | 23.1 |
| Same time on the latest known day | 43.7 | 39.3 | 48.3 |
| Last value | 45.5 | 23.1 | 52.3 |

- **Rolling:** models are retrained each month, using only outcomes known by then, and never see the
  outcomes they are scored on.
- **Uncertainty:** the hybrid's error is 7.0% lower than LightGBM's (95% interval 3.7 to 10.6), resampling
  whole weeks because overlapping forecasts share the same weather.
- **Why a hybrid:** LightGBM alone lost to the linear model in the first six hours. Trees follow the latest
  reading poorly and cannot go beyond levels seen in training: in January 2025, their first winter,
  LightGBM was 27 too low on average.
- **Locked holdout:** July 2026 onwards is reserved for one final comparison, and the code refuses to score
  it by default. The hybrid was chosen on the period above, so its figures may be slightly flattering.

`gridcast backtest` reproduces this in about ten minutes.

## Forecast ranges

Each forecast also gets a range meant to hold 80% (or 95%) of the time. Ranges are learned from the
hybrid's own errors in earlier months, and scored from April 2025 to June 2026
([full table](results/ranges.md)). Figures for the 80% range:

| Method | Held | Lowest to highest month | Average width | Interval score (lower is better) |
|---|---:|---:|---:|---:|
| **Fixed: usual size of past errors that far ahead** | 79.8% | 68% to 86% | 54.8 | **79.4** |
| Scaled: stretched by a predicted error size | 79.7% | 70% to 93% | 56.6 | 80.4 |
| LightGBM quantile regression, uncalibrated | 64.1% | 57% to 72% | 39.3 | 84.2 |

- **The simplest method is used.** Predicting the error size did not improve the score (95% interval: 3.2%
  worse to 0.9% better).
- **Quantile regression is overconfident.** Its 80% ranges held only 64% of the time.
- **The average hides drift.** The fixed ranges held 80% overall but only 68% in December 2025, when
  forecasts ran 10 gCO2/kWh too high on average. Adjusting to recent errors is what the method of Sanchela
  & Anand is meant to do, and it will be tested against these ranges.

`gridcast ranges` reproduces this from the backtest in about two minutes.

## Live forecasts

After each hourly snapshot, `gridcast issue` forecasts the next 48 hours from that snapshot and commits the
result to the [`data` branch](https://github.com/neharam27/gridcast-live/tree/data/forecasts).

- **Proof of timing:** each forecast has its own commit, and covers only half-hours that had not started when
  it was made. The code never replaces one, and the branch history would show it if anything did.
- **The model** is a file in `models/`, named by the day it was trained, and every forecast records which
  one made it. `gridcast train` makes a new one from all outcomes known that day, including the holdout
  period. Its design was fixed without looking at scores from that period.
- **Difference from the backtest:** models were tested on forecasts issued every six hours, but live ones are
  issued every hour, and with fresher weather forecasts. Live scores will show whether that matters.
- **Known limit:** the model does not know about public holidays.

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
- **Nothing is dropped:** misses stay in, including any caused by the holidays the model does not know about.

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

## Status page

`gridcast report --out site` writes one self-contained page showing how old the last snapshot is, which
hours were missed, how fresh each feed was and any problems found. The hourly workflow rebuilds it and
[publishes it](https://neharam27.github.io/gridcast-live/) with GitHub Pages. The snapshot's age is worked out in the reader's browser, so
a stopped collector shows up instead of leaving an old page that looks healthy.

## Run it

```
uv sync
uv run gridcast collect
uv run gridcast backfill --start 2024-01-01 --end 2026-12-22
uv run gridcast status
uv run gridcast report --out site
uv run gridcast features --start 2024-03-08 --end 2026-12-22
uv run --extra model gridcast backtest
uv run --extra model gridcast ranges
uv run --extra model gridcast train
uv run pytest -n auto
```

With Docker running, the streaming part is:

```
uv sync --all-extras
docker compose up -d --wait
uv run gridcast replay --start 2026-11-01 --end 2026-12-01
uv run gridcast consume --drain   # catch up and stop; omit --drain to keep running
uv run gridcast publish           # live data, until Ctrl+C
```

Set `GRIDCAST_BROKER=127.0.0.1:19092` to include the broker tests.

Backfill skips finished chunks, so it can be rerun after a failure.

## Automation

`collect.yml` is scheduled hourly and commits snapshots to a separate `data` branch as `github-actions[bot]`,
so `main` holds only human work. GitHub may delay or skip scheduled runs,
so it tries three times an hour and stops early if the last snapshot is under 50 minutes old. Any gaps
are left as gaps. In its first day that timer ran
only about every five hours, so since 24 December 2026 an outside timer also starts the workflow each hour.

## Roadmap

- [x] Collectors, bitemporal storage, tests, hourly logging
- [x] Streaming pipeline (Redpanda to DuckDB)
- [x] Data quality checks and status page
- [x] Model-ready table with leakage tests
- [x] Baselines and rolling-origin backtest
- [x] Forecast ranges, not just single values
- [x] Hourly live forecasts, saved before the outcome
- [x] Live scoring against NESO, with rules set in advance
- [ ] Chronos-2 with covariates
- [ ] Adaptive conformal intervals and drift detection
- [ ] Fuller public dashboard and EV-charging scheduler
