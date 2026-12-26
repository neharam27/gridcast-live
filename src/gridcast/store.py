"""Append-only Parquet storage."""

import os
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from .schema import SCHEMA


def write(data: pl.DataFrame, path: Path, schema: dict = SCHEMA) -> Path:
    """Write via a temporary file so an interrupted run never leaves a partial one."""
    if data.schema != pl.Schema(schema):
        raise ValueError(f"Unexpected schema: {data.schema}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    data.write_parquet(temporary, compression="zstd")
    os.replace(temporary, path)
    return path


def live_path(root: Path, source: str, now: datetime) -> Path:
    return root / "live" / source / f"{now:%Y-%m-%d}" / f"{now:%H%M%S}.parquet"


def _forecasts(root: Path, challenger: str | None) -> Path:
    return root / "challengers" / challenger if challenger else root / "forecasts"


def forecast_path(root: Path, issued_at: datetime, challenger: str | None = None) -> Path:
    """Where a forecast is saved: the project's own, or a named challenger's."""
    folder = _forecasts(root, challenger)
    return folder / f"{issued_at:%Y-%m-%d}" / f"{issued_at:%H%M%S}.parquet"


def forecast_files(root: Path, challenger: str | None = None) -> list[Path]:
    """Every forecast issued so far, oldest first."""
    return sorted(_forecasts(root, challenger).glob("*/*.parquet"))


def history_path(root: Path, name: str, start: datetime, end: datetime) -> Path:
    return root / "history" / name / f"{start:%Y%m%d}-{end:%Y%m%d}.parquet"


def scan(root: Path, kind: str = "*", source: str = "*") -> pl.LazyFrame:
    files = sorted((root).glob(f"{kind}/{source}/**/*.parquet"))
    return pl.scan_parquet(files) if files else pl.LazyFrame(schema=SCHEMA)


def recent(root: Path, now: datetime, hours: int = 24) -> pl.DataFrame:
    """Live snapshots from the last `hours`, opening only the day folders that can hold them."""
    since = now - timedelta(hours=hours)
    days = {f"{since + timedelta(days=i):%Y-%m-%d}" for i in range(hours // 24 + 2)}
    files = [f for day in sorted(days) for f in sorted(root.glob(f"live/*/{day}/*.parquet"))]
    data = pl.read_parquet(files) if files else pl.DataFrame(schema=SCHEMA)
    return data.filter(pl.col("collected_at") >= since)


def first_snapshot(root: Path, source: str = "neso") -> datetime | None:
    """When live logging began, read from the oldest file name."""
    oldest = min(root.glob(f"live/{source}/*/*.parquet"), default=None)
    if oldest is None:
        return None
    return datetime.strptime(f"{oldest.parent.name} {oldest.stem}+0000", "%Y-%m-%d %H%M%S%z")
