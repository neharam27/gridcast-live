# Results in detail

[Back to the overview](../README.md)

Every experiment, including the ones that did not work. Where the rules for a choice were committed
before its results, the section says so. The final test comes first. Every other section uses only data from before
July 2026.

## The final test

Every model and setting was chosen on data from before July 2026. Issue times from 1 July to 19 December 2026 were then
scored once. The [rules](../src/gridcast/final.py) were
[committed before the run](https://github.com/neharam27/gridcast-live/commit/2b88be8)
([full table](../results/final.md)):

| Question | Final test | Earlier backtest | Answer |
|---|---:|---:|---|
| **Does the combination with Chronos-3 beat the hybrid alone?** | **14.2%** less error (9.4 to 19.2) | 10.1% | **Yes** |
| Does the combination beat Chronos-3 small alone? | 7.4% (2.8 to 11.4) | 8.0% | Yes |
| Does the hybrid beat LightGBM alone? | 8.6% (4.3 to 13.2) | 7.4% | Yes |
| Does the hybrid beat the same time on the latest known day? | 56.4% (49.6 to 61.7) | 63.1% | Yes |
| Did the hybrid's 80% range hold 75% to 85% of the time? | 74.8% | 80.4% | No, just short |
| Did the combination's 80% range? | 79.6% | 82.4% | Yes |
| Do self-adjusting ranges have a smaller weekly gap? | 22.8% (-21.1 to 53.8) | 22.0% | Not clearly |
| Charging overnight: does GridCast beat a timer? | 0.9% less carbon (-0.2 to 2.0) | 1.2% | Not clearly |
| Charging within a day and a half: does it? | 22.7% (17.3 to 28.1) | 26.0% | Yes |

- **The main finding held.** The combination's average error was 15.7 gCO2/kWh, against 18.3 for the hybrid and 16.9 for
  Chronos-3 small. It beat the hybrid in all six months.
- **The hybrid got worse.** Its error rose from 16.2 to 18.3, and reached 23.8 in December. Its ranges, sized on
  earlier errors, were therefore slightly too narrow.
- **For one night's charging, a timer does about as well.** The small lead seen earlier did not clearly repeat.
- **Nothing was changed afterwards.** The hybrid is still the main live forecast. Whether the combination replaces it is
  decided by the live scores, under [rules set earlier](live.md#chronos-3-and-a-combination-on-trial).
- **A correction to the rules.** They say that every forecast has readings for its full 48 hours. In fact NESO's record
  lacks 1.2% of the half-hours, mostly after 18:00 on 19 December. These are left out for every model.
- **Limits:** NESO is not compared, as it does not say when its past forecasts were issued. The intervals rest on 25 weeks,
  and only the first question is the main one: with nine, one could pass by luck.

The locked period is now used up. The live scores are the only untouched test left. `gridcast final` refuses to run while
its result exists, and `gridcast final --rehearse` runs the same steps on January to June 2026.

## Backtest results

Mean absolute error in gCO2/kWh, January 2025 to June 2026, 48 hours ahead
([full table](../results/backtest.md)):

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
- **Locked holdout:** July 2026 onwards was kept for the [final test](#the-final-test), and the code refuses to score
  it by default. The hybrid, the holiday inputs and the fix for low forecasts were chosen on the period above,
  so its figures may be slightly flattering. In the final test its error was 18.3.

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
wins again from January to June 2026 ([full table](../results/variants.md)).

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

## What each data source adds

The hybrid was retrained 11 times, each time without one group of inputs, over the same 18 months. The
[rules](../src/gridcast/ablation.py) were committed before the results. The full model's error is 16.2
([full table](../results/ablation.md)):

| Without | Rise in error (95% interval) |
|---|---:|
| **All wind information** | **99.6%** (88.4 to 111.5) |
| Everything from Open-Meteo | 22.2% (17.9 to 27.1) |
| Everything from Elexon | 17.1% (12.7 to 21.6) |
| Calendar and clock | 16.2% (11.9 to 20.7) |
| Wind speed | 12.4% (9.6 to 15.5) |
| Generation now | 12.4% (7.7 to 17.1) |
| Sunshine | 9.3% (7.3 to 11.3) |
| Wind power forecast | 7.6% (5.6 to 9.8) |
| Demand forecast | 2.9% (2.1 to 3.8) |
| Temperature | 2.1% (0.0 to 4.3) |
| Recent carbon readings | 1.5% (0.6 to 2.3) |

- **Wind matters most, and one source hides the other.** Removing the wind power forecast or the wind speeds
  costs 8% or 12%. Removing both doubles the error. Testing one input at a time would have missed this.
- **Both suppliers earn their place.** Without either Elexon or Open-Meteo, the error rises by about a fifth.
- **Recent carbon readings add little,** as what is generating now says nearly the same thing. A low rank here
  means that other inputs can stand in, not that the information is useless.
- **Nothing is dropped.** No smaller version beat the full model in 2025, which the rules required.
- **Temperature is borderline.** Its interval only just clears zero, and with 11 tests one so close could be
  luck.
- **Limit:** each version learned to do without its inputs. A feed that fails suddenly would hurt more.

`gridcast ablation` reproduces this. It takes about half an hour, and carries on where it stopped if
interrupted.

## Forecast ranges

Each forecast also gets a range meant to hold 80% (or 95%) of the time. Ranges are learned from the
hybrid's own errors in earlier months, and scored from April 2025 to June 2026
([full table](../results/ranges.md)). Figures for the 80% range:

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
held in a week was from the promise. Figures for the 80% range ([full table](../results/adaptive.md)):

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
  results, so it is only [on trial live](live.md#self-adjusting-ranges-on-trial).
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
10 gCO2/kWh soonest is used ([full table](../results/drift.md)):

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
continue it, from February 2025 to June 2026 ([full table](../results/zeroshot.md)):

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
  Six variants were tried, so the best one's lead may be slightly flattering.

### Combining the two models

The hybrid and Chronos-3 make different mistakes, so a mix of the two can beat both. This uses Chronos-3 small, the
version that runs live, over the same 17 months ([full table](../results/combination.md)):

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
  the hybrid with Chronos-3 base, over the same months, had already shown promise. The [final test](#the-final-test)
  and the live scores are the independent tests.

To reproduce the combination, run `gridcast combine` after the steps below.

To reproduce, run `uv sync --extra foundation`, then `gridcast zeroshot amazon/chronos-3-base` for each model
(with `--no-covariates` for the first column) and `gridcast compare`. All six took about 25 minutes on a laptop
graphics card with 4 GB.

## Charging an electric car

What is the forecast good for? The [live page](https://neharam27.github.io/gridcast-live/) picks the cleanest hours to
charge a car before it is needed. Plans were tested on every day from February 2025 to June 2026, using the carbon
measured in the hours each one picked ([full table](../results/schedule.md)).

A forecast has to beat more than charging right away. The real rival is a **timer** set to the hours that were
cleanest on average in all earlier months, which needs no forecast.

| Plugged in, and charging needed | GridCast vs right away | Timer vs right away | GridCast vs timer |
|---|---:|---:|---:|
| **18:00 to 07:00, 4 hours (main case)** | **26.1%** less carbon | 25.2% | **1.2%** (0.8 to 1.7) |
| 18:00 to 07:00, 8 hours | 14.2% | 12.9% | 1.5% (1.3 to 1.8) |
| 08:00 to 18:00, 4 hours | 10.6% | 9.1% | 1.7% (1.0 to 2.4) |
| **18:00 to 06:00 two days later, 4 hours** | **44.3%** | 24.8% | **26.0%** (23.1 to 28.7) |

- **For one night, a timer is almost enough.** The forecast beat it only slightly, because the early hours are
  usually the cleanest anyway. In the [final test](#the-final-test) that small lead was no longer clear.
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
