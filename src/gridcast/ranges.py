"""Forecast ranges, learned from the mistakes the model made in earlier months.

The errors come from the rolling backtest, so they are true forecasting errors. Errors on the
training rows would be smaller and would give ranges that are too narrow.
"""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import polars as pl

from .backtest import BUCKET_HOURS, HOLDOUT, lead_bucket, months, weekly_gain
from .models import LIGHTGBM, inputs

LEVELS = (0.8, 0.95)
FIRST_TEST = datetime(2025, 4, 1, tzinfo=UTC)  # leaves three months of errors to learn from
ROUNDS = 150
KEYS = ["origin", "step", "valid_at", "target", "point"]

# For each level, how far the lower and upper ends sit from the point forecast.
Offsets = Iterator[tuple[np.ndarray, np.ndarray]]


def _tails(level: float) -> tuple[float, float]:
    return (1 - level) / 2, (1 + level) / 2


def _boost(past: pl.DataFrame, target: np.ndarray, settings: dict) -> Callable:
    names = [name for name in inputs(past) if name != "error"]

    def matrix(table: pl.DataFrame) -> np.ndarray:
        return table.select(names).cast(pl.Float32).to_numpy()

    data = lgb.Dataset(matrix(past), target, feature_name=names)
    model = lgb.train(LIGHTGBM | {"num_leaves": 31} | settings, data, ROUNDS)
    return lambda table: model.predict(matrix(table))


def _by_lead(past: pl.DataFrame, test: pl.DataFrame, values: np.ndarray, q: float) -> np.ndarray:
    """The q-quantile of `values` among past rows a similar time ahead."""
    past_block, test_block = (t.select(lead_bucket()).to_series().to_numpy() for t in (past, test))
    result = np.empty(test.height)
    for block in np.unique(test_block):
        result[test_block == block] = np.quantile(values[past_block == block], q)
    return result


def fixed(past: pl.DataFrame, test: pl.DataFrame) -> Offsets:
    """The usual size of past errors that far ahead. Same width in every situation."""
    errors = past["error"].to_numpy()
    for level in LEVELS:
        low, high = _tails(level)
        yield _by_lead(past, test, errors, low), _by_lead(past, test, errors, high)


def scaled(past: pl.DataFrame, test: pl.DataFrame) -> Offsets:
    """Predict how large the error will be, then stretch the usual range by that amount.

    How far errors stray from their predicted size is measured on weeks held out from that
    prediction. Measuring it on the same rows would make the ranges too narrow.
    """

    def size(rows: pl.DataFrame) -> Callable:
        predict = _boost(rows, np.abs(rows["error"].to_numpy()), {"objective": "l2"})
        return lambda table: np.maximum(predict(table), 1.0)

    errors = past["error"].to_numpy()
    week = past["origin"].dt.truncate("1w").dt.epoch("d").to_numpy() // 7
    ratios = np.empty(past.height)
    for fold in (0, 1):
        held_out = week % 2 == fold
        predicted = size(past.filter(~held_out))(past.filter(held_out))
        ratios[held_out] = errors[held_out] / predicted
    expected = size(past)(test)
    for level in LEVELS:
        low, high = (expected * _by_lead(past, test, ratios, q) for q in _tails(level))
        yield low, high


def quantile(past: pl.DataFrame, test: pl.DataFrame) -> Offsets:
    """LightGBM trained directly on the two ends of the range, with no calibration."""
    errors = past["error"].to_numpy()
    for level in LEVELS:
        low, high = (
            _boost(past, errors, {"objective": "quantile", "alpha": q})(test) for q in _tails(level)
        )
        yield np.minimum(low, high), np.maximum(low, high)


METHODS = {"fixed": fixed, "scaled": scaled, "quantile": quantile}


def run(
    table: pl.DataFrame,
    points: pl.DataFrame,
    methods: dict[str, Callable] = METHODS,
    start: datetime = FIRST_TEST,
    workers: int = 4,
    limit: datetime = HOLDOUT,
) -> pl.DataFrame:
    """Ranges for each month from `start`, using only errors that could be seen before it began.

    `points` holds past forecasts: origin, step and point.
    """
    if points["origin"].max() >= limit:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")
    rows = table.join(points.select("origin", "step", "point"), on=["origin", "step"])
    rows = rows.filter(pl.col("target").is_not_null(), pl.col("point").is_not_nan())
    end = points["origin"].max().replace(day=1, hour=0)
    end = pl.Series([end]).dt.offset_by("1mo").item()

    def month(span: tuple[datetime, datetime]) -> pl.DataFrame:
        lower, upper = span
        past = rows.filter(pl.col("target_known_at") <= lower)
        test = rows.filter(pl.col("origin").is_between(lower, upper, closed="left"))
        past = past.with_columns(error=pl.col("target") - pl.col("point")).drop("point")
        hidden = test.drop("target", "target_known_at", "point")
        point, results = test["point"].to_numpy(), []
        for name, method in methods.items():
            for level, (low, high) in zip(LEVELS, method(past, hidden), strict=True):
                ends = pl.DataFrame(
                    {"low": np.maximum(point + low, 0), "high": np.maximum(point + high, 0)}
                )
                labels = pl.lit(name).alias("method"), pl.lit(level).alias("level")
                results.append(test.select(KEYS).with_columns(*labels, *ends))
        return pl.concat(results)

    with ThreadPoolExecutor(workers) as pool:
        return pl.concat(pool.map(month, months(start, end)))


def with_scores(ranges: pl.DataFrame) -> pl.DataFrame:
    """Add whether each range held, its width, and its interval score.

    The interval score (lower is better) is the width plus a penalty for each unit the outcome
    falls outside. A range cannot do well by being needlessly wide or falsely confident.
    """
    low, high, target = pl.col("low"), pl.col("high"), pl.col("target")
    outside = (low - target).clip(0) + (target - high).clip(0)
    return ranges.with_columns(
        held=target.is_between(low, high),
        width=high - low,
        score=high - low + 2 / (1 - pl.col("level")) * outside,
    )


def score(ranges: pl.DataFrame, by: pl.Expr | None = None) -> pl.DataFrame:
    group = pl.lit("all").alias("group") if by is None else by.alias("group")
    return (
        with_scores(ranges)
        .group_by(group, "level", "method")
        .agg(
            coverage=pl.col("held").mean(),
            width=pl.col("width").mean(),
            score=pl.col("score").mean(),
        )
        .sort("group", "level", "score")
    )


def report(ranges: pl.DataFrame) -> str:
    """The results as Markdown."""
    overall = score(ranges)
    monthly = score(ranges, pl.col("origin").dt.strftime("%Y-%m"))
    scored = with_scores(ranges).pivot("method", index=["origin", "step", "level"], values="score")
    names = overall["method"].unique().sort().to_list()
    lines = [
        f"Issue times from {ranges['origin'].min():%Y-%m-%d} to "
        f"{ranges['origin'].max():%Y-%m-%d}. Widths and scores in gCO2/kWh. Lower scores win.",
    ]
    for level in LEVELS:
        lines += [
            "",
            f"## {level:.0%} ranges",
            "",
            "| Method | Held | Lowest month | Highest month | Width | Interval score "
            "| Score cut vs fixed (95% interval) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in overall.filter(pl.col("level") == level).iter_rows(named=True):
            name = row["method"]
            held = monthly.filter(pl.col("level") == level, pl.col("method") == name)["coverage"]
            gain = "-"
            if name != "fixed" and "fixed" in names:
                part = scored.filter(pl.col("level") == level)
                middle, low, high = weekly_gain(part, pl.col(name), pl.col("fixed"))
                gain = f"{middle:.1f}% ({low:.1f} to {high:.1f})"
            cells = [name, f"{row['coverage']:.1%}", f"{held.min():.0%}", f"{held.max():.0%}"]
            cells += [f"{row['width']:.1f}", f"{row['score']:.1f}", gain]
            lines.append(f"| {' | '.join(cells)} |")
        leads = score(ranges.filter(pl.col("level") == level), lead_bucket())
        lines += [
            "",
            "Share held (and width) by hours ahead:",
            "",
            "| Hours ahead | " + " | ".join(names) + " |",
            "|---|" + "---:|" * len(names),
        ]
        for block in leads["group"].unique().sort():
            cells = [f"{block}-{block + BUCKET_HOURS}"]
            for name in names:
                match = (pl.col("group") == block) & (pl.col("method") == name)
                row = leads.row(by_predicate=match, named=True)
                cells.append(f"{row['coverage']:.0%} ({row['width']:.0f})")
            lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"
