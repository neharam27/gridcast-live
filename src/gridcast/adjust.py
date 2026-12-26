"""Issue the main forecast again with ranges that adjust themselves, as a live trial.

`adaptive` explains the method. The rules there kept the fixed ranges, so this is a trial only.
The speed on trial had the lowest interval score over the whole backtest, which was seen before it
was picked. New forecasts are therefore the only fair test of it.

Nothing is remembered between runs. The levels are worked out each time from the ranges already
issued and the first published reading of each half-hour, so anyone can repeat the calculation.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import quality, store
from .adaptive import BLOCK, ENDS, RULES, Levels, error_table, offsets, summarise
from .backtest import HOLDOUT
from .combine import VERSION
from .live import FORECAST, FRESH, steps_ahead

NAME = "adaptive-ranges"
RULE = "aci 0.05"


def save_setup(points: pl.DataFrame, path: Path) -> dict:
    """Store what live use needs: the rule, and the quantiles of the hybrid's past errors.

    The last forecasts reach two days into the locked period, so those readings are left out.
    """
    rows = points.filter(
        pl.col("valid_at") < HOLDOUT, pl.col("target").is_not_null(), pl.col("point").is_not_nan()
    )
    kind, rate = RULES[RULE]
    errors = (rows["target"] - rows["point"]).to_numpy()
    content = {
        "name": f"{kind}-{rate}-{rows['origin'].max():%Y-%m-%d}-v{VERSION}",
        "kind": kind,
        "rate": rate,
        "errors": error_table(rows["step"].to_numpy(), errors).round(2).tolist(),
    }
    path.write_text(json.dumps(content) + "\n", encoding="utf-8", newline="\n")
    return content


def learn(issued: pl.DataFrame, readings: pl.DataFrame, setup: dict, now: datetime) -> Levels:
    """The levels at `now`, from ranges issued before it and readings first seen by then."""
    levels = Levels(setup["kind"], setup["rate"])
    first = (
        quality.clean(readings.filter(pl.col("series") == "carbon_actual"))
        .filter(pl.col("collected_at") <= now)
        .sort("collected_at")
        .group_by("valid_at")
        .agg(actual=pl.col("value").first(), seen=pl.col("collected_at").first())
    )
    rows = (
        issued.filter(pl.col("issued_at") < now)
        .with_columns(step=steps_ahead())
        .join(first, on="valid_at")
        .sort("issued_at", "valid_at")
    )
    if rows.is_empty():
        return levels
    # Each reading counts at the first issue time that could have used it.
    times = issued.filter(pl.col("issued_at") < now)["issued_at"].unique().sort()
    times = times.dt.epoch("us").to_numpy()
    turn = np.searchsorted(times, rows["seen"].dt.epoch("us").to_numpy())
    block, valid = BLOCK[rows["step"].to_numpy()], rows["valid_at"].dt.epoch("us").to_numpy()
    target, ends = rows["actual"].to_numpy(), rows.select(ENDS).to_numpy()
    for number in np.unique(turn):
        new = turn == number
        levels.update(*summarise(block[new], valid[new], target[new], ends[new]))
    return levels


def forecast(main: pl.DataFrame, levels: Levels, setup: dict) -> pl.DataFrame:
    """The main forecast, with its range ends replaced."""
    block = BLOCK[main.select(steps_ahead()).to_series().to_numpy()]
    distance = offsets(np.array(setup["errors"]), levels.aim)[block]
    ends = np.maximum(main["forecast"].to_numpy()[:, None] + distance, 0)
    return main.with_columns(
        model=pl.col("model") + f" with {setup['name']}",
        **{name: pl.Series(ends[:, number]) for number, name in enumerate(ENDS)},
    ).select(pl.col(name).cast(dtype) for name, dtype in FORECAST.items())


def issue(root: Path, path: Path, now: datetime) -> Path:
    """Save the newest main forecast with adjusted ranges. Files are never replaced."""
    files = store.forecast_files(root)
    if not files:
        raise FileNotFoundError(f"No main forecast in {root}")
    main = pl.read_parquet(files[-1])
    issued_at = main["issued_at"][0]
    if not timedelta(0) <= now - issued_at <= FRESH:
        raise ValueError(f"No main forecast from the last {FRESH}: newest is {issued_at}")
    out = store.forecast_path(root, issued_at, NAME)
    if out.exists():
        raise FileExistsError(f"{out} was already issued")
    setup = json.loads(path.read_text(encoding="utf-8"))
    earlier = store.forecast_files(root, NAME)
    issued = pl.read_parquet(earlier) if earlier else pl.DataFrame(schema=FORECAST)
    readings = store.scan(root, "live", "neso").filter(pl.col("series") == "carbon_actual")
    levels = learn(issued, readings.collect(), setup, issued_at)
    result = forecast(main, levels, setup).filter(pl.col("valid_at") > now)
    return store.write(result, out, FORECAST)
