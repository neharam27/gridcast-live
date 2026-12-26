"""Score the live forecasts against what happened, side by side with NESO's.

The rules are explained in the README. They were committed before any live score was computed.
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from . import quality, store
from .backtest import BUCKET_HOURS, weekly_gain
from .live import FORECAST

PERIOD = timedelta(minutes=30)
FINAL_AFTER = timedelta(hours=48)  # NESO revises its readings for a day or two
WEEKS_NEEDED = 8  # before that, the page does not name a winner
LEVELS = (80, 95)
KEYS = ["issued_at", "valid_at"]


def outcomes(actual: pl.DataFrame) -> pl.DataFrame:
    """Each half-hour's reading: the last one seen up to FINAL_AFTER its end, then frozen."""
    return (
        quality.clean(actual)
        .filter(pl.col("collected_at") <= pl.col("valid_at") + PERIOD + FINAL_AFTER)
        .sort("collected_at")
        .group_by("valid_at")
        .agg(actual=pl.col("value").last())
    )


def pairs(forecasts: pl.DataFrame, neso: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """One row per half-hour that both forecasts covered and that has a reading.

    NESO's forecast is the one saved in the same snapshot, so both had the same moment to work
    from. Only the first forecast in each clock hour counts, so an extra run adds no weight.
    """
    first = pl.col("issued_at") == pl.col("issued_at").min().over(
        pl.col("issued_at").dt.truncate("1h")
    )
    theirs = neso.filter(pl.col("series") == "carbon_forecast").select(
        "valid_at", issued_at="known_at", neso="value"
    )
    return (
        forecasts.filter(first)
        .join(theirs, on=KEYS)
        .join(outcomes(neso.filter(pl.col("series") == "carbon_actual")), on="valid_at")
        .with_columns(
            origin=pl.col("issued_at"),
            hours_ahead=(pl.col("valid_at") - pl.col("issued_at")).dt.total_hours()
            // BUCKET_HOURS
            * BUCKET_HOURS,
            final=pl.col("valid_at") + PERIOD + FINAL_AFTER <= now,
        )
        .sort(KEYS)
    )


def load(root: Path, now: datetime) -> pl.DataFrame:
    files = store.forecast_files(root)
    forecasts = pl.read_parquet(files) if files else pl.DataFrame(schema=FORECAST)
    neso = store.scan(root, "live", "neso").filter(
        pl.col("series").is_in(["carbon_forecast", "carbon_actual"])
    )
    return pairs(forecasts, neso.collect(), now)


def summary(rows: pl.DataFrame) -> dict | None:
    """Mean absolute errors, and how often the ranges held."""
    if rows.is_empty():
        return None
    ours, theirs = ((pl.col(c) - pl.col("actual")) for c in ("forecast", "neso"))
    measures = {
        "ours": ours.abs().mean(),
        "neso": theirs.abs().mean(),
        "ours_bias": ours.mean(),
        "neso_bias": theirs.mean(),
        "count": pl.len(),
    }
    for level in LEVELS:
        held = pl.col("actual").is_between(pl.col(f"low_{level}"), pl.col(f"high_{level}"))
        measures[f"held_{level}"] = held.mean()
    span = rows["issued_at"].max() - rows["issued_at"].min()
    result = {
        "all": rows.select(**measures).row(0, named=True),
        "leads": rows.group_by("hours_ahead").agg(**measures).sort("hours_ahead").to_dicts(),
        "forecasts": rows["issued_at"].n_unique(),
        "half_hours": rows["valid_at"].n_unique(),
        "final": rows["final"].mean(),
        "first": rows["issued_at"].min(),
        "last": rows["valid_at"].max(),
        "weeks_needed": WEEKS_NEEDED,
        "gain": None,
    }
    if span >= timedelta(weeks=WEEKS_NEEDED):
        result["gain"] = weekly_gain(rows, ours.abs(), theirs.abs())
    return result


def challenge(rows: pl.DataFrame, root: Path, name: str) -> dict | None:
    """Score a challenger on exactly the rows that the main forecast and NESO are scored on."""
    files = store.forecast_files(root, name)
    if not files:
        return None
    theirs = pl.read_parquet(files).select(
        *KEYS, rival="forecast", rival_low="low_80", rival_high="high_80"
    )
    rows = rows.join(theirs, on=KEYS)
    if rows.is_empty():
        return None
    errors = {
        name: (pl.col(column) - pl.col("actual")).abs().mean()
        for name, column in (("rival", "rival"), ("ours", "forecast"), ("neso", "neso"))
    }
    held = pl.col("actual").is_between(pl.col("rival_low"), pl.col("rival_high"))
    measures = errors | {"held_80": held.mean(), "count": pl.len()}
    return {
        "name": name,
        "all": rows.select(**measures).row(0, named=True),
        "leads": rows.group_by("hours_ahead").agg(**measures).sort("hours_ahead").to_dicts(),
        "forecasts": rows["issued_at"].n_unique(),
        "first": rows["issued_at"].min(),
    }


def challenge_report(result: dict | None) -> str:
    if result is None:
        return "No challenger forecast can be scored yet.\n"
    lines = [
        f"{result['name']}: {result['forecasts']} forecasts since {result['first']:%Y-%m-%d %H:%M} "
        "UTC, all three scored on the same half-hours.",
        "",
        "| Hours ahead | Challenger error | GridCast error | NESO error | 80% range held | Pairs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    blocks = [(f"{b['hours_ahead']}-{b['hours_ahead'] + BUCKET_HOURS}", b) for b in result["leads"]]
    for name, block in [*blocks, ("All", result["all"])]:
        lines.append(
            f"| {name} | {block['rival']:.1f} | {block['ours']:.1f} | {block['neso']:.1f} "
            f"| {block['held_80']:.0%} | {block['count']:,} |"
        )
    return "\n".join(lines) + "\n"


def report(result: dict | None) -> str:
    """The scores as Markdown."""
    if result is None:
        return "No live forecast can be scored yet.\n"
    lines = [
        f"{result['forecasts']} forecasts issued since {result['first']:%Y-%m-%d %H:%M} UTC, "
        f"covering {result['half_hours']} half-hours with a reading. "
        f"{result['final']:.0%} of readings are final.",
        "",
        "| Hours ahead | GridCast error | NESO error | 80% range held | 95% range held | Pairs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    blocks = [(f"{b['hours_ahead']}-{b['hours_ahead'] + BUCKET_HOURS}", b) for b in result["leads"]]
    for name, block in [*blocks, ("All", result["all"])]:
        lines.append(
            f"| {name} | {block['ours']:.1f} | {block['neso']:.1f} "
            f"| {block['held_80']:.0%} | {block['held_95']:.0%} | {block['count']:,} |"
        )
    if result["gain"] is None:
        lines += ["", f"Too early to name a winner: that needs {WEEKS_NEEDED} weeks of forecasts."]
    else:
        middle, low, high = result["gain"]
        verdict = f"{middle:.1f}% (95% interval {low:.1f} to {high:.1f}). Below zero favours NESO."
        lines += ["", f"Cut in error compared with NESO: {verdict}"]
    return "\n".join(lines) + "\n"
