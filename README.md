# GridCast Live

**When will Great Britain's electricity be cleanest?** GridCast forecasts its carbon intensity 48 hours ahead,
every hour. Each forecast is published before the outcome is known, then scored in public against the
grid operator's own.

### [See the live dashboard](https://neharam27.github.io/gridcast-live/) · [Read the story](docs/article.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charging-dark.svg">
  <img src="docs/charging-light.svg" width="760" alt="Carbon cut by choosing when to charge a car. With one night to choose from, a timer cuts 25% and GridCast 26%. With two nights, a timer cuts 25% and GridCast 44%.">
</picture>

## What I found

1. **A carbon forecast is worth most when you can wait.** Charging a car within one night, a simple timer saves
   almost as much carbon as a forecast. With a second night to choose from, the forecast saves
   **44%**, against 25% for the timer. In the final test: 44% against 27%. [Details](docs/results.md#charging-an-electric-car)
2. **A trained model and a pretrained one are better together.** Mixing my model with Amazon's Chronos-3, which was
   never trained on this problem, cut the error by **10%** compared with my model alone, and by **14%** in the final test. But Chronos-3 needs
   weather and demand forecasts too: without them, its error doubles.
   [Details](docs/results.md#pretrained-models)
3. **A method from a 2026 paper did not carry over.** Its self-adjusting ranges, meant to hold 80% of the time, held
   93% here because they became far too wide. A simpler method from 2021 did much better. It did not clearly beat fixed ranges, so it is on live trial.
   [Details](docs/results.md#ranges-that-adjust-themselves)

These come from backtests on up to 18 months of past data, in which every forecast used only what was known at the time.

**The final test agreed.** I locked away July to December 2026, published the questions, then scored those months once. Of
nine questions, six got a yes, including the main one. My model's own ranges held slightly too rarely, and for one
night's charging the forecast no longer clearly beat a timer. [All nine answers](docs/results.md#the-final-test)

**Live, it is too early to say.** Forecasts began on 24 December 2026, and naming a winner needs eight weeks. As of
27 December the grid operator (NESO) is ahead overall. The [dashboard](https://neharam27.github.io/gridcast-live/) has
today's scores.

## Why the results can be trusted

- **Nothing is forecast in hindsight.** Each live forecast is
  [committed publicly](https://github.com/neharam27/gridcast-live/tree/data/forecasts) before the half-hours it covers.
- **No peeking at the future.** Every value stores when it became known, and tests fail if a later one leaks in.
- **Rules before results.** For the main choices, how to decide was committed before the results were seen.
- **Failures stay in.** Ideas that did not work are reported beside those that did.
- **A locked test period.** July to December 2026 was scored once, after the
  [rules were published](https://github.com/neharam27/gridcast-live/commit/2b88be8), and nothing was changed afterwards.

## How it works

```mermaid
flowchart LR
  A["Every hour<br>NESO, Elexon, Open-Meteo"] --> B["Check and save<br>with the time each value was known"]
  B --> C["Forecast 48 hours<br>trained model, and Chronos-3 on trial"]
  C --> D["Publish<br>before the outcome"]
  D --> E["Score<br>against NESO"]
  E --> F["Dashboard<br>scores, drift alarm, car planner"]
```

| Data source | Used for |
|---|---|
| [NESO Carbon Intensity API](https://carbonintensity.org.uk/) | What is being forecast, and the official forecast to compare with |
| [Elexon Insights](https://bmrs.elexon.co.uk/) | Generation by fuel; wind and demand forecasts |
| [Open-Meteo](https://open-meteo.com/) | Weather forecasts at nine sites |

Both suppliers of inputs matter: retrained without Elexon the error rises 17%, and without Open-Meteo 22%. Without any
wind information, it doubles. [Details](docs/results.md#what-each-data-source-adds)

The main model is a ridge regression whose errors are corrected by LightGBM. It runs on GitHub Actions at no cost.
A separate streaming pipeline (Redpanda to DuckDB) stores each observation exactly once, even if it crashes midway.

## The research question

Nicolaysen (2026), [*Zero-shot time-series foundation models against the Khepri v1.5 baselines
for 96-hour carbon-intensity forecasts*](https://arxiv.org/abs/2611.02895), found that pretrained
forecasting models beat statistical baselines on nine Nordic bidding zones. That study was
retrospective, used no covariates, and its 14-day post-release holdout was inconclusive.

This project asks whether the finding holds **prospectively**, in a different grid, once weather
and operator forecasts are added, and whether locally adaptive conformal intervals
([Sanchela & Anand, 2026](https://arxiv.org/abs/2611.37953)) stay calibrated through sudden shifts.

## Read more

- **[The story in five minutes](docs/article.md):** what I asked, what I found and what went wrong
- **[Results in detail](docs/results.md):** every experiment, with its limits
- **[Live forecasts and how they are scored](docs/live.md):** the scoring rules, the trials and the dashboard
- **[Data, streaming and checks](docs/data.md):** leak prevention, known gaps and the streaming pipeline

## Run it

You need [uv](https://docs.astral.sh/uv/). No keys or accounts are needed for the data.

```
uv sync
uv run gridcast collect                 # save what is known right now
uv run gridcast report --out site       # build the dashboard
uv run pytest -n auto
```

<details>
<summary>Reproduce the backtests</summary>

Chronos-3 needs PyTorch, which is a download of several gigabytes on Windows.

```
uv run gridcast backfill --start 2024-01-01 --end 2026-12-22
uv run gridcast features --start 2024-03-08 --end 2026-12-22
uv sync --extra model --extra foundation
uv run --no-sync gridcast backtest
uv run --no-sync gridcast ablation
uv run --no-sync gridcast ranges
uv run --no-sync gridcast adaptive
uv run --no-sync gridcast drift
uv run --no-sync gridcast zeroshot amazon/chronos-3-small
uv run --no-sync gridcast combine
uv run --no-sync gridcast schedule
uv run --no-sync gridcast train
```

Backfill skips finished chunks, so it can be rerun after a failure.
</details>

<details>
<summary>Run the streaming pipeline (needs Docker)</summary>

```
uv sync --all-extras
docker compose up -d --wait
uv run gridcast replay --start 2026-11-01 --end 2026-12-01
uv run gridcast consume --drain   # catch up and stop; omit --drain to keep running
uv run gridcast publish           # live data, until Ctrl+C
```

Set `GRIDCAST_BROKER=127.0.0.1:19092` to include the broker tests.
</details>

## What's next

- [ ] Eight weeks of live scores
- [ ] A decision on whether the combination becomes the main forecast
