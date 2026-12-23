"""Append-only Parquet storage."""

import os
from datetime import datetime
from pathlib import Path

import polars as pl

from .schema import SCHEMA


def write(data: pl.DataFrame, path: Path) -> Path:
    """Write via a temporary file so an interrupted run never leaves a partial one."""
    if data.schema != pl.Schema(SCHEMA):
        raise ValueError(f"Unexpected schema: {data.schema}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    data.write_parquet(temporary, compression="zstd")
    os.replace(temporary, path)
    return path


def live_path(root: Path, source: str, now: datetime) -> Path:
    return root / "live" / source / f"{now:%Y-%m-%d}" / f"{now:%H%M%S}.parquet"


def history_path(root: Path, name: str, start: datetime, end: datetime) -> Path:
    return root / "history" / name / f"{start:%Y%m%d}-{end:%Y%m%d}.parquet"


def scan(root: Path, kind: str = "*", source: str = "*") -> pl.LazyFrame:
    files = sorted((root).glob(f"{kind}/{source}/**/*.parquet"))
    return pl.scan_parquet(files) if files else pl.LazyFrame(schema=SCHEMA)
