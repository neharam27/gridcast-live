# GridCast Live

Live 48-hour carbon-intensity forecasts for the Great Britain power grid, issued before
the outcome is known and scored in public against the grid operator's own forecast.

> **Status:** forecasts are issued every hour, before the outcome is known, and saved publicly. They are
> scored against NESO as readings arrive, though it is too early to name a winner. Backtest results are below.
>
> **[See the live dashboard](https://neharam27.github.io/gridcast-live/)**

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
| Calendar | British local time, weekday, month, [bank holidays](https://www.gov.uk/bank-holidays) and the Christmas period |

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
| **Hybrid: linear, with LightGBM correcting its errors** | **16.2** | **12.5** | **18.6** |
| LightGBM alone | 18.3 | 16.2 | 20.8 |
| Linear (ridge) | 19.6 | 13.8 | 22.7 |
| Same time on the latest known day | 43.7 | 39.3 | 48.3 |
| Last value | 45.5 | 23.1 | 52.3 |

- **Rolling:** models are retrained each month, using only outcomes known by then, and never see the
  outcomes they are scored on.
- **Uncertainty:** the hybrid's error is 11.1% lower than LightGBM's (95% interval 7.1 to 15.6), resampling
  whole weeks because overlapping forecasts share the same weather.
- **Why a hybrid:** LightGBM alone lost to the linear model in the first six hours. Trees follow the latest
  reading poorly and cannot go beyond levels seen in training: in January 2025, their first winter,
  LightGBM was 29 too low on average.
- **Locked holdout:** July 2026 onwards is reserved for one final comparison, and the code refuses to score
  it by default. The hybrid, the holiday inputs and the fix for low forecasts were chosen on the period above,
  so its figures may be slightly flattering.

`gridcast backtest` reproduces this in about ten minutes.

### Bank holidays

The first version did not know about holidays and forecast far too much carbon on them. Three fixes were
compared on the backtest, under a rule set beforehand: adopt one only if it cuts the error on holidays and
does not raise it overall. The best treats a holiday as a Sunday and marks 24 December to 1 January.

| Mean absolute error (bias) | Before | After |
|---|---:|---:|
| 13 bank holidays | 23.3 (+17.4) | **17.3** (-1.5) |
| 24 December to 1 January | 32.9 (+30.4) | **21.3** (+11.0) |
| Every half-hour | 17.35 (-1.5) | **16.96** (-1.6) |

- **Small sample:** it did better on 7 of the 13 holidays, with the largest gains where the first version was
  most wrong. The Christmas figures rest mostly on one Christmas.
- **Overall:** the error is 2.2% lower (95% interval 0.1 to 4.6).

These figures are from before the next fix.

### Impossibly low forecasts

GB carbon intensity rarely falls below 40, because some gas plants always run. The linear part of the hybrid
did not know that. Where the hybrid said under 10, the outcome averaged 43. In the first two days of live
forecasts, all 413 scored values under 40 were too low.

Four fixes were tested, under rules committed first: choose on 2025, then adopt the choice only if it clearly
wins again from January to June 2026 ([full table](results/variants.md)).

| Mean absolute error | 2025 | Jan-Jun 2026 | Forecasts under 40 (bias) |
|---|---:|---:|---:|
| Before | 16.87 | 17.15 | 5,140 (-18.9) |
| A minimum, from past readings | 16.75 | 16.96 | 5,140 (-12.4) |
| **Trees also see the linear forecast** | **16.17** | **16.39** | 1,783 (-9.5) |
| Linear part fitted to the logarithm | 17.56 | 17.17 | 2,175 (-9.0) |
| Both of the last two | 16.37 | 16.47 | 1,673 (-5.9) |

- **Confirmed on later data:** the choice cut the error by 4.4% in 2026 (95% interval 2.0 to 7.3).
- **Better, not solved:** 380 of 209,664 forecasts are still under 30, and are 23 too low on average.
- **Limits:** the problem was found by looking at the whole period and at live scores, so 2026 was not
  entirely unseen. Only the choice between fixes was.

`gridcast variants` reproduces this in about half an hour.

## Forecast ranges

Each forecast also gets a range meant to hold 80% (or 95%) of the time. Ranges are learned from the
hybrid's own errors in earlier months, and scored from April 2025 to June 2026
([full table](results/ranges.md)). Figures for the 80% range:

| Method | Held | Lowest to highest month | Average width | Interval score (lower is better) |
|---|---:|---:|---:|---:|
| **Fixed: usual size of past errors that far ahead** | 80.4% | 71% to 87% | 51.6 | **75.1** |
| Scaled: stretched by a predicted error size | 79.5% | 67% to 93% | 53.4 | 76.7 |
| LightGBM quantile regression, uncalibrated | 62.4% | 56% to 72% | 36.2 | 81.4 |

- **The simplest method is used.** Predicting the error size made the score 2.2% worse (95% interval 0.2 to
  4.6).
- **Quantile regression is overconfident.** Its 80% ranges held only 62% of the time.
- **The average hides drift.** The fixed ranges held 80% overall, but 72% in November 2025 and 71% in June
  2026, when forecasts ran 12 gCO2/kWh too low on average. The next section tests ranges that adjust to recent errors.

`gridcast ranges` reproduces this from the backtest in about two minutes.

### Ranges that adjust themselves

Here each end of a range moves out after being missed too often, and back in when it is hardly ever missed. Two
updates were tested: ACI ([Gibbs & Candes, 2021](https://arxiv.org/abs/2106.00170)) and LACI
([Sanchela & Anand, 2026](https://arxiv.org/abs/2611.37953)), which gives most weight to misses that come in
clusters. Both were made for one step ahead. Forecasts here cover 48 hours, so each six-hour block adjusts
separately and learns from an outcome only once it is published, up to two days later.

The rules were committed first: choose the candidate with the best interval score in 2025, and adopt it only if from
January to June 2026 its weekly gap is clearly smaller and its score no worse. The weekly gap is how far the share
held in a week was from the promise. Figures for the 80% range ([full table](results/adaptive.md)):

| Method | Held | Lowest to highest month | Weekly gap | Width | Score 2025 | Score Jan-Jun 2026 |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed (in use)** | 80.4% | 71% to 87% | 7.6 | 51.6 | 74.8 | 75.5 |
| ACI, slow (0.02 a day), chosen on 2025 | 79.7% | 72% to 85% | 6.8 | 50.9 | 73.7 | 76.0 |
| ACI, 0.05 a day, on live trial | 79.9% | 75% to 84% | 5.9 | 51.2 | 74.0 | 74.4 |
| LACI, best speed (0.02) | 93.0% | 88% to 96% | 13.0 | 79.6 | 85.2 | 90.0 |

- **Not adopted.** In 2026 the chosen version cut the weekly gap by 7.9%, but the 95% interval runs from -11.2 to
  24.4, so that could be chance.
- **A faster version looks better, with hindsight.** At 0.05 a day the worst month held 75% instead of 71%, and June
  2026 held 77%. Over all 15 months its weekly gap was 22% smaller (6.8 to 34.9). But it was picked after seeing these
  results, so it is only [on trial live](#self-adjusting-ranges-on-trial).
- **LACI made ranges far too wide here.** Its 80% ranges held 93% of the time. This follows from its design: it
  averages mostly over bad spells, so it believes misses are more common than they are. The published algorithm did the same
  on simple simulated errors, one step ahead, where 80% ranges held 90% to 93%. The paper aims for good coverage in
  every short window and accepts wider ranges. This project's score charges for width.
- **Differences from the paper:** the two ends adjust separately, the local window uses coverage as it happened, and
  speeds are per day of outcomes.
- **Limits:** the drift in November 2025 and June 2026 was already known when this was designed.

`gridcast adaptive` reproduces this in under a minute.

## Drift alarm

Any forecast is off on some days. The alarm looks for errors that lean the same way day after day. Each day gets one
number, the average error over every distance ahead. A running total ([CUSUM, Page, 1954](https://doi.org/10.1093/biomet/41.1-2.100))
adds up whatever goes beyond 5 gCO2/kWh in one direction, and the alarm starts when it reaches a limit.

The rules were committed first. Five alarms each got the limit that gives one false alarm a year, measured on
simulated years made of real weeks from 2025 with each month's average error removed. The one that noticed a lean of
10 gCO2/kWh soonest is used ([full table](results/drift.md)):

| Days to notice a lean of | 5 | 10 | 20 |
|---|---:|---:|---:|
| **Running total, allowance 5 (in use)** | 57.8 | **22.6** | 8.3 |
| Running total, allowance 2.5 | 52.5 | 22.6 | 10.0 |
| Average of 28 days | 53.8 | 23.4 | 11.7 |
| Average of 14 days | 61.8 | 25.1 | 9.2 |
| Average of 7 days | 77.1 | 42.8 | 9.1 |

- **Close at the top:** the first two are practically tied, and which leads can depend on the random draw.
- **Six alarms in 18 months**, where chance alone would give one or two. In June 2026, forecasts ran more than
  20 too low nearly every day from the 20th. The alarm came on the 25th.
- **Not every bad month is drift.** Ranges also held too rarely in November 2025, but forecasts then were only 4 too high
  on average and scattered both ways. No alarm rang, as this one looks only for errors that lean one way.
- **It describes, more than it predicts.** Forecasts issued during a "too low" alarm were 5.3 too low, against 0.8
  otherwise, but the 95% interval for that gap just includes zero. After "too high" alarms the lean had already gone.
- **Correcting forecasts did not clearly help.** Twelve ways of taking off the recent average error were tried. The best
  in 2025 cut the error by only 0.6% from January to June 2026 (95% interval -1.9 to 3.5), so none is used.

**Live**, the alarm is worked out again every hour from the scored forecasts of the model in use, and shown on the
[live page](https://neharam27.github.io/gridcast-live/). A new model starts afresh. The first full day needs forecasts
from every distance ahead, so checking starts about three days after a model does. The alarm changes no forecast. It is
a prompt to look for the cause.

`gridcast drift` reproduces this in under a minute.

## Pretrained models

Can a model that has never been trained on this problem compete? Amazon's [Chronos-3](https://huggingface.co/amazon/chronos-3-base)
and [Chronos-2](https://huggingface.co/amazon/chronos-2) were each given six weeks of history and asked to
continue it, from February 2025 to June 2026 ([full table](results/zeroshot.md)):

| Mean absolute error in gCO2/kWh | Carbon readings only | With demand, wind, weather and calendar |
|---|---:|---:|
| **Chronos-3 base** (473M parameters) | 32.1 | **15.1** |
| Chronos-3 small (156M) | 32.4 | 15.6 |
| Chronos-2 (120M) | 33.3 | 17.7 |
| Trained hybrid, for comparison | - | 16.0 |

- **Extra information decides it.** Without it, every pretrained model has about twice the hybrid's error.
  With it, errors fall by 47% to 53%. The study this project extends used no such inputs.
- **Chronos-3 base beats the trained hybrid** by 5.5% (95% interval 0.9 to 9.9), mostly in the first six hours (9.1
  against 12.3). From about 36 hours ahead they are level.
- **Chronos-3 small is about level** with it: 2.3% lower error (-2.6 to 7.1). Before the hybrid's low forecasts were
  fixed, small led by 6.7% and base by 9.7%.
- **Chronos-2 does not**: its error is 10.7% higher than the hybrid's (4.7 to 16.8).
- **Its ranges are narrower but slightly overconfident:** base's 80% range held 75.7% of the time.
- **No sharing within a batch.** By default Chronos-3 lets the series in a batch inform each other. In a
  backtest these are different issue times, so earlier forecasts would see later data. It is switched off.
- **Limits:** Amazon states that Chronos-3 saw no data after 15 January 2025, which cannot be checked here.
  Six variants were tried, so the best one's lead may be slightly flattering. The holdout is still unused.

### Combining the two models

The hybrid and Chronos-3 make different mistakes, so a mix of the two can beat both. This uses Chronos-3 small, the
version that runs live, over the same 17 months ([full table](results/combination.md)):

| Model | Average error | 80% range held | 80% range width |
|---|---:|---:|---:|
| **Weighted combination** | **14.4** | 82.4% | 48.3 |
| Plain average | 14.4 | - | - |
| Chronos-3 small | 15.6 | 76.2% | 45.0 |
| Trained hybrid | 16.0 | 80.4% | 51.6 |

- **It beats both parts:** by 10.1% against the hybrid (95% interval 7.6 to 12.5) and 8.0% against Chronos-3 small
  (5.4 to 10.4).
- **How it works:** weights for each six-hour block are relearned monthly from earlier outcomes only. Chronos-3 gets
  85% of the weight in the first six hours, and 40% by the end of the second day.
- **Weights add little:** they cut the plain average's error by only 0.4% (0.1 to 0.6).
- **Ranges** average the two models' range ends. Ranges are scored from April 2025, once there are errors to learn from.
- **Limits:** the choice between methods followed rules written into the code first. But an earlier look at averaging
  the hybrid with Chronos-3 base, over the same months, had already shown promise. The locked period and the live
  scores are the independent tests.

To reproduce the combination, run `gridcast combine` after the steps below.

To reproduce, run `uv sync --extra foundation`, then `gridcast zeroshot amazon/chronos-3-base` for each model
(with `--no-covariates` for the first column) and `gridcast compare`. All six took about 25 minutes on a laptop
graphics card with 4 GB.

## Charging an electric car

What is the forecast good for? The [live page](https://neharam27.github.io/gridcast-live/) picks the cleanest hours to
charge a car before it is needed. Plans were tested on every day from February 2025 to June 2026, using the carbon
measured in the hours each one picked ([full table](results/schedule.md)).

A forecast has to beat more than charging right away. The real rival is a **timer** set to the hours that were
cleanest on average in all earlier months, which needs no forecast.

| Plugged in, and charging needed | GridCast vs right away | Timer vs right away | GridCast vs timer |
|---|---:|---:|---:|
| **18:00 to 07:00, 4 hours (main case)** | **26.1%** less carbon | 25.2% | **1.2%** (0.8 to 1.7) |
| 18:00 to 07:00, 8 hours | 14.2% | 12.9% | 1.5% (1.3 to 1.8) |
| 08:00 to 18:00, 4 hours | 10.6% | 9.1% | 1.7% (1.0 to 2.4) |
| **18:00 to 06:00 two days later, 4 hours** | **44.3%** | 24.8% | **26.0%** (23.1 to 28.7) |

- **For one night, a timer is almost enough.** The forecast beats it clearly but only slightly, because the early hours are
  usually the cleanest anyway.
- **Flexibility is what makes a forecast valuable.** With a choice between two nights, it knows which one is
  cleaner, and a timer does not.
- **It is close to the limit:** GridCast got 92% of the greatest possible cut in the main case. The combination with
  Chronos-3 did slightly better, at 26.5% less carbon than charging right away.
- **Charging in one go** did as well as stopping and starting.
- **Rules came first:** the main case, the timer and the test for beating it were committed before any result.
- **Limits:** these figures use the average carbon intensity of all generation. Extra demand is often met by gas, so moving a charge can
  change real emissions by more or less than this. A 7 kW charger, used every day, is assumed for the 1.1 kg a night saved.

**Live record:** each night, the page also scores the main case with the last forecast issued before 18:00, beside the
timer, NESO's forecast and the best possible hours. The timer is fixed at what was learned before July 2026. Nights with a missing
reading or without a forecast from the last three hours are left out for every plan.

`gridcast schedule` reproduces the backtest in under a minute, once `backtest`, `ranges` and `zeroshot amazon/chronos-3-small` have run.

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
[`models/combination.json`](models/combination.json), learned before July 2026. Once it has forecasts to score, all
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
uv run --extra model gridcast adaptive
uv run --extra model gridcast drift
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
- [x] Bank holidays and the Christmas period
- [x] Chronos-2 and Chronos-3, without and with covariates
- [x] Chronos-3 on trial in the live forecasts
- [x] Weighted combination of both models, on trial live
- [x] Fix for impossibly low forecasts
- [x] Adaptive conformal intervals: tested, and on trial live
- [x] Drift alarm, on the live page
- [x] Public dashboard: forecast, cleanest hours and track record
- [x] EV-charging scheduler, tested against a timer
- [ ] Final comparison on the locked period, ablations and write-up
