"""Combine the trained hybrid with Chronos-3, using only errors known at the time.

Rules set before seeing results: the plain average is used unless learned weights are clearly
better, and the combination is used only if it clearly beats both models. "Clearly" means that the
95% interval for the cut in error is above zero. The way of making ranges with the lower interval
score, averaged over both levels, is used.
"""

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import store
from .backtest import HOLDOUT, improvement, lead_bucket, months
from .backtest import report as score_report
from .live import FORECAST
from .ranges import LEVELS, fixed
from .ranges import score as range_score

KEYS = ["origin", "step", "valid_at", "target"]
MODELS = ("hybrid", "chronos")
FIRST_RANGES = datetime.fromisoformat("2025-04-01T00:00:00+00:00")  # as for the hybrid
KNOWN_AFTER = timedelta(hours=1)  # a reading appears about an hour after its half-hour starts
WEIGHTS = np.linspace(0, 1, 21)
VERSION = 2  # raise when the hybrid changes; 2: its trees see its linear forecast


def join(ours: pl.DataFrame, theirs: pl.DataFrame, ranges: pl.DataFrame) -> pl.DataFrame:
    """One row per forecast half-hour, with both models' forecasts and range ends."""
    keys = ["origin", "step"]
    ends = [f"{end}_{level * 100:.0f}" for level in LEVELS for end in ("low", "high")]
    table = (
        ours.select(*KEYS, "hybrid")
        .drop_nulls()
        .join(
            theirs.select(
                *keys, pl.col("point").alias("chronos"), *(pl.col(e).alias(f"c_{e}") for e in ends)
            ),
            on=keys,
        )
    )
    for level in LEVELS:
        name = f"{level * 100:.0f}"
        part = ranges.filter(pl.col("method") == "fixed", pl.col("level") == level)
        part = part.select(*keys, pl.col("low", "high").name.map(lambda c, n=name: f"h_{c}_{n}"))
        table = table.join(part, on=keys, how="left")
    if table["origin"].max() >= HOLDOUT:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")
    return table.sort(keys)


def best_weights(past: pl.DataFrame) -> dict[int, float]:
    """The hybrid's share, for each block of hours ahead, that had the least error so far."""
    result = {}
    for (block,), rows in past.group_by(lead_bucket().alias("block")):
        ours, theirs, target = (rows[name].to_numpy() for name in (*MODELS, "target"))
        errors = [np.abs(w * ours + (1 - w) * theirs - target).mean() for w in WEIGHTS]
        result[block] = float(WEIGHTS[int(np.argmin(errors))])
    return result


def _monthly(table: pl.DataFrame, start: datetime, function: Callable) -> pl.DataFrame:
    """Apply `function(past, month)` to each month, where `past` was known before it began."""
    end = pl.Series([table["origin"].max().replace(day=1, hour=0)]).dt.offset_by("1mo").item()
    parts = []
    for lower, upper in months(start, end):
        past = table.filter(pl.col("valid_at") + KNOWN_AFTER <= lower)
        month = table.filter(pl.col("origin").is_between(lower, upper, closed="left"))
        parts.append(function(past, month))
    return pl.concat(parts)


def points(table: pl.DataFrame) -> pl.DataFrame:
    """Add both combinations: `average` and `weighted`."""

    def weigh(past: pl.DataFrame, month: pl.DataFrame) -> pl.DataFrame:
        # The first month has no past, so it uses equal shares.
        weights = best_weights(past) if past.height else {}
        share = lead_bucket().replace_strict(weights, default=0.5, return_dtype=pl.Float64)
        return month.with_columns(
            weighted=share * pl.col("hybrid") + (1 - share) * pl.col("chronos")
        )

    start = table["origin"].min().replace(day=1, hour=0)
    return _monthly(table, start, weigh).with_columns(
        average=(pl.col("hybrid") + pl.col("chronos")) / 2
    )


def spans(table: pl.DataFrame, point: str) -> pl.DataFrame:
    """Two ways to make ranges for the combination, beside each model's own."""

    def learn(past: pl.DataFrame, month: pl.DataFrame) -> pl.DataFrame:
        past = past.with_columns(error=pl.col("target") - pl.col(point))
        columns = {}
        for level, (low, high) in zip(LEVELS, fixed(past, month), strict=True):
            name = f"{level * 100:.0f}"
            columns[f"p_low_{name}"] = np.maximum(month[point].to_numpy() + low, 0)
            columns[f"p_high_{name}"] = np.maximum(month[point].to_numpy() + high, 0)
        return month.with_columns(**{name: pl.Series(v) for name, v in columns.items()})

    table = _monthly(table, FIRST_RANGES, learn)
    parts = []
    for level in LEVELS:
        name = f"{level * 100:.0f}"

        def ends(prefix: str, name: str = name) -> tuple[pl.Expr, pl.Expr]:
            return pl.col(f"{prefix}_low_{name}"), pl.col(f"{prefix}_high_{name}")

        middle = [(ours + theirs) / 2 for ours, theirs in zip(ends("h"), ends("c"), strict=True)]
        methods = {
            "hybrid": ends("h"),
            "chronos": ends("c"),
            "combination, past errors": ends("p"),
            "combination, averaged ends": middle,
        }
        parts += [
            table.select(
                *KEYS,
                pl.lit(method).alias("method"),
                pl.lit(level).alias("level"),
                low=low,
                high=high,
            )
            for method, (low, high) in methods.items()
        ]
    return pl.concat(parts).drop_nulls()


def report(table: pl.DataFrame) -> str:
    """The results as Markdown, ending with the decisions the rules lead to."""
    scored = points(table).select(*KEYS, *MODELS, "average", "weighted")

    def gain(model: str, reference: str) -> tuple[str, bool]:
        middle, low, high = improvement(scored, model, reference)
        return f"{middle:.1f}% ({low:.1f} to {high:.1f})", low > 0

    text, weights_win = gain("weighted", "average")
    chosen = "weighted" if weights_win else "average"
    gains = {model: gain(chosen, model) for model in MODELS}
    ranges = range_score(spans(points(table), chosen))
    new = ranges.filter(pl.col("method").str.starts_with("combination"))
    best = new.group_by("method").agg(pl.col("score").mean()).sort("score")["method"][0]
    lines = [
        score_report(scored, "hybrid").rstrip(),
        "",
        f"Ranges, from {FIRST_RANGES:%Y-%m-%d}:",
        "",
        "| Method | Range | Held | Width | Interval score |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {row['method']} | {row['level']:.0%} | {row['coverage']:.1%} "
            f"| {row['width']:.1f} | {row['score']:.1f} |"
            for row in ranges.sort("level", "score").iter_rows(named=True)
        ),
        "",
        "Decisions, by the rules set beforehand:",
        "",
        f"- Learned weights cut the plain average's error by {text}, so the {chosen} is used.",
        *(f"- It cuts the error of {model} alone by {text}." for model, (text, _) in gains.items()),
        "- The combination is " + ("" if all(ok for _, ok in gains.values()) else "not ") + "used.",
        f"- Ranges: {best}.",
    ]
    return "\n".join(lines) + "\n"


def save_weights(table: pl.DataFrame, path: Path) -> dict:
    """Store the weights for live use, learned from the whole backtest.

    The last forecasts reach two days into the locked period, so those readings are left out.
    """
    table = table.filter(pl.col("valid_at") < HOLDOUT)
    weights = dict(sorted(best_weights(table).items()))
    content = {
        "name": f"combination-{table['origin'].max():%Y-%m-%d}-v{VERSION}",
        "partner": "chronos-3-small",
        "hybrid_share": {str(block): round(weight, 2) for block, weight in weights.items()},
    }
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    return content


def blend(ours: pl.DataFrame, theirs: pl.DataFrame, weights: dict) -> pl.DataFrame:
    """Combine two issued forecasts from the same snapshot, for periods that both cover."""
    if ours["issued_at"].unique().to_list() != theirs["issued_at"].unique().to_list():
        raise ValueError("The two forecasts were not issued from the same snapshot")
    share = {int(block): weight for block, weight in weights["hybrid_share"].items()}
    first = pl.col("issued_at").dt.offset_by("30m").dt.offset_by("-1us").dt.truncate("30m")
    ends = [name for name in FORECAST if name.startswith(("low_", "high_"))]
    return (
        ours.join(theirs, on=["issued_at", "valid_at"], suffix="_theirs")
        .with_columns(step=(pl.col("valid_at") - first).dt.total_minutes() // 30)
        .with_columns(_share=lead_bucket().replace_strict(share, return_dtype=pl.Float64))
        .with_columns(
            forecast=pl.col("_share") * pl.col("forecast")
            + (1 - pl.col("_share")) * pl.col("forecast_theirs"),
            model=pl.lit(weights["name"]),
            **{end: (pl.col(end) + pl.col(f"{end}_theirs")) / 2 for end in ends},
        )
        .sort("valid_at")
        .select(pl.col(name).cast(dtype) for name, dtype in FORECAST.items())
    )


def issue(root: Path, partner: Path, weights: Path, now: datetime) -> Path:
    """Combine the partner's new forecast with the main one, and save the result once."""
    theirs = pl.read_parquet(partner)
    issued_at = theirs["issued_at"][0]
    main = store.forecast_path(root, issued_at)
    if not main.exists():
        raise FileNotFoundError(f"No main forecast from the same snapshot: {main}")
    content = json.loads(weights.read_text(encoding="utf-8"))
    result = blend(pl.read_parquet(main), theirs, content).filter(pl.col("valid_at") > now)
    path = store.forecast_path(root, issued_at, "combination")
    if path.exists():
        raise FileExistsError(f"{path} was already issued")
    return store.write(result, path, FORECAST)
