"""How much does each data source add? Retrain the hybrid without it and see how much worse it gets.

The removed inputs are blanked in training and in forecasting alike, so the model learns to do
without them. This is not the same as a feed failing for an hour, when a model that relies on it is
caught out.

Rules set before seeing any result:

1. A source clearly helps if the 95% interval for the rise in error without it, resampling whole
   weeks, is above zero. Every group is reported, whatever it shows.
2. An input is dropped from the live model only if the version without it has the lowest error of
   all in 2025, the full model included, and also clearly beats the full model from January to June
   2026.

Groups overlap in what they know. If two sources carry the same information, removing either one
costs little, so a small rise does not mean that a source is useless. That is why `all wind
information` and `everything from Elexon` are removed together too.
"""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from .backtest import BUCKET_HOURS, KEYS, comparable, lead_bucket, run, score, weekly_gain
from .models import hybrid
from .variants import CONFIRM

FULL = "hybrid"
GROUPS = {
    "recent carbon readings": ("carbon_",),
    "generation now": ("gen_",),
    "demand forecast": ("demand_forecast",),
    "wind power forecast": ("wind_forecast",),
    "wind speed": ("wind_speed_",),
    "sunshine": ("shortwave_radiation_",),
    "temperature": ("temperature_",),
    "calendar and clock": ("local_hour", "weekday", "month", "festive"),
    "all wind information": ("wind_forecast", "wind_speed_"),
    "everything from Open-Meteo": ("wind_speed_", "shortwave_radiation_", "temperature_"),
    "everything from Elexon": ("gen_", "demand_forecast", "wind_forecast"),
}


def blank(table: pl.DataFrame, prefixes: tuple[str, ...]) -> pl.DataFrame:
    """The table with every input that starts with one of `prefixes` emptied."""
    names = [name for name in table.columns if name.startswith(prefixes)]
    if not names:
        raise ValueError(f"No input starts with any of {prefixes}")
    return table.with_columns(pl.lit(None, dtype=table.schema[n]).alias(n) for n in names)


def without(prefixes: tuple[str, ...], model: Callable = hybrid) -> Callable:
    """The model, trained and used without these inputs."""

    def forecast(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
        return model(blank(train, prefixes), blank(test, prefixes))

    return forecast


def backtest(table: pl.DataFrame, folder: Path) -> None:
    """Run each group on its own and save it, so that an interrupted run can carry on."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, prefixes in GROUPS.items():
        path = folder / f"{name}.parquet"
        if path.exists():
            continue
        print(f"Without {name}", flush=True)
        part = path.with_suffix(".part")
        run(table, {name: without(prefixes)}).write_parquet(part)
        os.replace(part, path)


def load(folder: Path, full: pl.DataFrame) -> pl.DataFrame:
    """The full model's forecasts beside those without each group."""
    rows = full.select(*KEYS, FULL)
    for name in GROUPS:
        part = pl.read_parquet(folder / f"{name}.parquet").select("origin", "step", name)
        rows = rows.join(part, on=["origin", "step"], how="left", maintain_order="left")
    return comparable(rows)


def rise(rows: pl.DataFrame, name: str) -> tuple[float, float, float]:
    """Percentage by which the error rises without a group, with a 95% interval."""
    worse, full = ((pl.col(c) - pl.col("target")).abs() for c in (name, FULL))
    middle, low, high = weekly_gain(rows, worse, full)
    return -middle, -high, -low


def decide(rows: pl.DataFrame) -> tuple[str, bool]:
    """The version with the lowest error in 2025, and whether it replaces the full model."""
    early = rows.filter(pl.col("origin") < CONFIRM)
    errors = {n: (early[n] - early["target"]).abs().mean() for n in (FULL, *GROUPS)}
    best = min(errors, key=errors.get)
    if best == FULL:
        return best, False
    return best, rise(rows.filter(pl.col("origin") >= CONFIRM), best)[2] < 0


def report(rows: pl.DataFrame) -> str:
    """The results as Markdown, the most useful group first."""
    overall = {r["model"]: r for r in score(rows).iter_rows(named=True)}
    buckets = {
        (r["model"], r["group"]): r["mae"] for r in score(rows, lead_bucket()).iter_rows(named=True)
    }
    first, last = 0, 48 - BUCKET_HOURS
    rises = {name: rise(rows, name) for name in GROUPS}
    lines = [
        f"The hybrid retrained without each group of inputs, issue times from "
        f"{rows['origin'].min():%Y-%m-%d} to {rows['origin'].max():%Y-%m-%d}. Errors in gCO2/kWh. "
        "Groups overlap, so the rises do not add up.",
        "",
        "| Without | MAE | Rise in error (95% interval) | Bias | MAE 0-6 h | MAE 42-48 h |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in (FULL, *sorted(GROUPS, key=lambda n: -rises[n][0])):
        row = overall[name]
        change = "-" if name == FULL else "{:+.1f}% ({:+.1f} to {:+.1f})".format(*rises[name])
        label = "nothing (the full model)" if name == FULL else name
        lines.append(
            f"| {label} | {row['mae']:.2f} | {change} | {row['bias']:+.1f} "
            f"| {buckets[name, first]:.1f} | {buckets[name, last]:.1f} |"
        )
    clear = [name for name in GROUPS if rises[name][1] > 0]
    unclear = [name for name in GROUPS if name not in clear]
    best, drop = decide(rows)
    lines += [
        "",
        f"Clearly helps: {', '.join(clear) or 'none'}.",
        "",
        f"Not clear: {', '.join(unclear) or 'none'}.",
        "",
        "Lowest error in 2025: "
        + ("the full model, so nothing is dropped." if best == FULL else f"without {best}. ")
        + (
            ""
            if best == FULL
            else f"It {'replaces' if drop else 'does not replace'} the full model."
        ),
    ]
    return "\n".join(lines) + "\n"
