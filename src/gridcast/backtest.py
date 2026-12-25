"""Rolling backtest: retrain each month on what was known, then forecast that month."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import numpy as np
import polars as pl

from .features import training_rows

# Models are chosen and tuned before this date. Later data is for one final comparison.
HOLDOUT = datetime(2026, 7, 1, tzinfo=UTC)
FIRST_TEST = datetime(2025, 1, 1, tzinfo=UTC)
KEYS = ["origin", "step", "valid_at", "target"]
BUCKET_HOURS = 6

Model = Callable[[pl.DataFrame, pl.DataFrame], np.ndarray]


def months(start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
    edges = pl.datetime_range(start, end, "1mo", closed="left", eager=True).to_list()
    return list(zip(edges, [*edges[1:], end], strict=True))


def run(
    table: pl.DataFrame,
    models: dict[str, Model],
    start: datetime = FIRST_TEST,
    end: datetime = HOLDOUT,
    use_holdout: bool = False,
    workers: int = 4,
) -> pl.DataFrame:
    """Predictions for every issue time in [start, end), one column per model."""
    if end > HOLDOUT and not use_holdout:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")

    def forecast(span: tuple[datetime, datetime]) -> pl.DataFrame:
        lower, upper = span
        train = training_rows(table, lower)
        test = table.filter(pl.col("origin").is_between(lower, upper, closed="left"))
        if train.is_empty() or test.is_empty():
            raise ValueError(f"No rows to train on or to forecast for {lower:%Y-%m}")
        # Outcomes are hidden from the model, not merely ignored by it.
        hidden = test.drop("target", "target_known_at")
        predictions = {name: model(train, hidden) for name, model in models.items()}
        print(f"{lower:%Y-%m}: trained on {train.height:,}, forecast {test.height:,}", flush=True)
        return test.select(KEYS).with_columns(pl.DataFrame(predictions))

    with ThreadPoolExecutor(workers) as pool:
        return pl.concat(pool.map(forecast, months(start, end)))


def comparable(predictions: pl.DataFrame) -> pl.DataFrame:
    """Rows with an outcome and a forecast from every model, so all are scored on the same ones."""
    return predictions.fill_nan(None).drop_nulls()


def score(predictions: pl.DataFrame, by: pl.Expr | None = None) -> pl.DataFrame:
    """Mean absolute error, root mean squared error and bias per model."""
    rows = comparable(predictions)
    names = [name for name in rows.columns if name not in KEYS]
    group = pl.lit("all").alias("group") if by is None else by.alias("group")
    error = pl.col("forecast") - pl.col("target")
    return (
        rows.with_columns(group)
        .unpivot(names, index=["group", "target"], variable_name="model", value_name="forecast")
        .group_by("group", "model", maintain_order=True)
        .agg(
            mae=error.abs().mean(),
            rmse=(error**2).mean().sqrt(),
            bias=error.mean(),
            rows=pl.len(),
        )
        .sort("group", maintain_order=True)
    )


def lead_bucket() -> pl.Expr:
    """Hours ahead, rounded down to a multiple of BUCKET_HOURS."""
    return pl.col("step") // (2 * BUCKET_HOURS) * BUCKET_HOURS


def weekly_gain(
    rows: pl.DataFrame, ours: pl.Expr, theirs: pl.Expr, draws: int = 2000, seed: int = 7
) -> tuple[float, float, float]:
    """Percentage by which the loss `ours` is lower than `theirs`, with a 95% interval.

    Whole weeks are resampled together. Overlapping forecasts share the same weather, so treating
    half-hours as independent would make the interval far too narrow.
    """
    weeks = (
        rows.group_by(pl.col("origin").dt.truncate("1w"))
        .agg(ours.sum().alias("ours"), theirs.sum().alias("theirs"))
        .sort("origin")
    )
    a, b = weeks["ours"].to_numpy(), weeks["theirs"].to_numpy()
    picks = np.random.default_rng(seed).integers(0, weeks.height, (draws, weeks.height))
    low, high = np.quantile(100 * (1 - a[picks].sum(axis=1) / b[picks].sum(axis=1)), [0.025, 0.975])
    return float(100 * (1 - a.sum() / b.sum())), float(low), float(high)


def improvement(
    predictions: pl.DataFrame, model: str, reference: str
) -> tuple[float, float, float]:
    """Percentage cut in mean absolute error against `reference`, with a 95% interval."""
    ours, theirs = ((pl.col(name) - pl.col("target")).abs() for name in (model, reference))
    return weekly_gain(comparable(predictions), ours, theirs)


def report(predictions: pl.DataFrame, reference: str | None = None) -> str:
    """The results as Markdown. Gains are against `reference`, or else the best simple model."""
    overall = score(predictions)
    names = overall.sort("mae")["model"].to_list()
    simple = [name for name in names if name in ("last value", "same time")]
    baseline = reference or simple[0]  # names are sorted by error
    lines = [
        f"Issue times from {predictions['origin'].min():%Y-%m-%d} to "
        f"{predictions['origin'].max():%Y-%m-%d}, {overall['rows'][0]:,} forecast half-hours. "
        "Errors in gCO2/kWh.",
        "",
        f"| Model | MAE | RMSE | Bias | MAE cut vs {baseline} (95% interval) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        row = overall.row(by_predicate=pl.col("model") == name, named=True)
        gain = "-"
        if name != baseline:
            middle, low, high = improvement(predictions, name, baseline)
            gain = f"{middle:.1f}% ({low:.1f} to {high:.1f})"
        lines.append(
            f"| {name} | {row['mae']:.1f} | {row['rmse']:.1f} | {row['bias']:+.1f} | {gain} |"
        )
    buckets = score(predictions, lead_bucket()).pivot("model", index="group", values="mae")
    lines += [
        "",
        "MAE by hours ahead:",
        "",
        "| Hours ahead | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for row in buckets.sort("group").iter_rows(named=True):
        hours = f"{row['group']}-{row['group'] + BUCKET_HOURS}"
        lines.append(f"| {hours} | " + " | ".join(f"{row[n]:.1f}" for n in names) + " |")
    return "\n".join(lines) + "\n"
