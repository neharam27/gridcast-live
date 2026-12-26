"""Run a pretrained model live beside the project's own, on the same snapshot.

It reads six weeks of the past, which the live log does not hold yet. The older days come from the
history downloads, one file a day, so each day is fetched only once.
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from . import foundation, store
from .features import HALF_HOUR
from .live import FORECAST, FRESH, MEMORY_HOURS
from .report import CHALLENGER as NAME

# The exact version that was backtested.
REVISION = "970fce788f2d59b637d65c748afc6e6ee580a14c"
SOURCES = ("neso_actual", "elexon_wind", "elexon_demand", "openmeteo")
DAYS = 45


def forecast(pipeline, data: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """Forecast from the newest snapshot, for periods that have not started at `now`."""
    live = data.filter(pl.col("known_at_kind") == "observed")
    issued_at = live["collected_at"].max()
    if issued_at is None or not timedelta(0) <= now - issued_at <= FRESH:
        raise ValueError(f"No snapshot from the last {FRESH}: newest is {issued_at}")
    table = foundation.run(pipeline, data, [issued_at])
    first = pl.col("origin").dt.offset_by("30m").dt.offset_by("-1us").dt.truncate("30m")
    return (
        table.with_columns(
            issued_at="origin",
            valid_at=first + pl.col("step") * HALF_HOUR,
            forecast="point",
            model=pl.lit(f"{NAME}@{REVISION[:7]}"),
        )
        .filter(pl.col("valid_at") > now)
        .select(pl.col(name).cast(dtype) for name, dtype in FORECAST.items())
    )


def read(root: Path, history: Path, now: datetime) -> pl.DataFrame:
    """Live snapshots, with downloaded history for the time before them."""
    past = store.scan(history, "history").collect()
    return pl.concat([past, store.recent(root, now, MEMORY_HOURS)])


def trim(history: Path, now: datetime) -> None:
    """Delete downloaded days that no forecast will read again."""
    oldest = f"{now - timedelta(days=DAYS):%Y%m%d}"
    for path in history.glob("history/*/*.parquet"):
        if path.stem < oldest:
            path.unlink()


def issue(root: Path, history: Path, now: datetime, pipeline) -> Path:
    """Save a forecast. Files are named by issue time and never replaced."""
    result = forecast(pipeline, read(root, history, now), now)
    path = store.forecast_path(root, result["issued_at"][0], NAME)
    if path.exists():
        raise FileExistsError(f"{path} was already issued")
    return store.write(result, path, FORECAST)
