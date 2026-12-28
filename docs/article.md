# Can a model that has never seen Britain's grid forecast its carbon?

[Back to the overview](../README.md) · [Live dashboard](https://neharam27.github.io/gridcast-live/)

*28 December 2026*

The same car, charged on the same charger, can cause twice as much carbon on one night as on another. When Britain is
windy, its electricity is clean. When it is still, gas plants fill the gap. So if you could see two days ahead, when should
you plug in?

GridCast Live tries to answer that. Every hour, it forecasts the carbon intensity of Great Britain's electricity for the
next 48 hours. It publishes each forecast before the outcome is known, then scores it in public beside the grid operator's
own.

## The question

Large models trained on huge collections of time series can now forecast data they were never trained on. A
[2026 paper by Nicolaysen](https://arxiv.org/abs/2611.02895) found that they beat standard statistical methods at
forecasting carbon intensity in nine Nordic zones. But it looked back at past data, and gave the models no weather
forecasts.

I wanted to know whether that would hold on another grid, with weather included, against a model built for the job, and
with forecasts nobody could adjust afterwards.

## Not cheating by accident

The easiest way to get an impressive forecast is to let the future leak into it. A weather reading that arrived on
Tuesday must not help a forecast made on Monday.

So every value is stored with two times: when it is about, and when it became known. A forecast can only read what was
known when it was made. A test deletes everything published later, and fails if a single input changes.

The data comes from three free sources: carbon readings from the operator, NESO; power generation and demand forecasts from
Elexon; and weather forecasts from Open-Meteo.

## Two models that make different mistakes

My own model has two parts. A linear regression makes the forecast, and LightGBM, which builds decision trees, corrects its
errors. In every test it was retrained each month, using only what was known by then.

The other is Amazon's Chronos-3, a pretrained model that has never been trained on this problem. Given only past carbon
readings, it did badly, with twice my model's error. Given weather and demand forecasts too, it caught up.

Then I mixed them. I kept July to December 2026 locked away, published nine questions and the rules for answering them, and
scored those months once:

| Average error, gCO2/kWh | First 6 hours | Hours 42 to 48 | All 48 hours |
|---|---:|---:|---:|
| My model | 14.2 | 20.5 | 18.3 |
| Chronos-3 small | 9.5 | 21.3 | 16.9 |
| **Both together** | **9.5** | **19.2** | **15.7** |

Chronos-3 is much better at the next few hours. My model is slightly better two days out. **Together, their error was 14%
lower than my model's alone**, with a 95% interval of 9% to 19%. The mix
beat my model in all six months, and Chronos-3 in five.

## What it means for a car

A forecast is only useful if it changes a decision. I compared three ways of choosing four hours to charge: start right
away, set a timer for the hours that are usually cleanest, or follow my model's forecast.

For a single night, the timer is nearly as good. Early mornings are usually the cleanest hours, and nobody needs a model to
know that. In the final test, the forecast did not clearly beat it.

With a second night to choose from, things change. **The forecast cut carbon by 44%, against 27% for the timer**, because it can
tell which night will be cleaner. The value is not in the forecast alone, but in having the freedom to act on it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charging-dark.svg">
  <img src="charging-light.svg" width="760" alt="Carbon cut by choosing when to charge a car, February 2025 to June 2026. With one night to choose from, a timer cuts 25% and GridCast 26%. With two nights, a timer cuts 25% and GridCast 44%.">
</picture>

*The same comparison on the 17 months before the final test, where the pattern was already clear.*

## What went wrong

- **My first model did not know about Christmas.** It went live on 24 December. On past Christmases, it had forecast far
  too much carbon. Treating holidays as Sundays and marking the Christmas week removed about two thirds of the excess.
- **It forecast the impossible.** Britain's carbon intensity rarely falls below 40, but my model sometimes said 10. Live
  scores exposed it within two days. Four fixes were tested on older data, and one was kept.
- **A new method did not carry over.** I tried [self-adjusting ranges from a 2026 paper](https://arxiv.org/abs/2611.37953).
  Ranges meant to hold 80% of the time held 93%, because they became far too wide.
- **My model got worse on the locked months.** Its error rose from 16.2 to 18.3, and its 80% ranges held 74.8% of the
  time, just under the 75% I had asked for.

## What I learned

**Test inputs in groups.** I retrained my model without each input, on the 18 months before the final test. Without the
wind power forecast, the error rose 8%. Without wind speeds, 12%. Neither looks
essential. Without both, it doubled. Each had been covering for the other.

**Publish the rules before the results.** It is easy to find a reason to prefer the version that won. Writing down how to
decide, in public and in advance, removes the temptation.

**Compare with something simple.** Against charging right away, my overnight forecast looks excellent. Against a timer, it
hardly matters. Both are true, but only one is useful.

## What is still open

NESO does not record when its past forecasts were issued, so the only fair comparison is live. Mine began on 24 December
2026, and I will not name a winner before eight weeks of scores. In the first four days, NESO was ahead overall.

These figures also use the average carbon of all electricity. Extra demand is often met by gas, so real savings from moving
a charge could be larger or smaller.

You can watch the [live scores](https://neharam27.github.io/gridcast-live/), read
[every experiment](results.md), or [run it yourself](../README.md#run-it).
