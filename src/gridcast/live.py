"""Train a model to be used live, and issue forecasts from the newest snapshot."""

import gzip
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from . import store
from .features import STEPS, build, training_rows
from .models import Hybrid, Linear, fit_hybrid
from .ranges import LEVELS, fixed
from .schema import SCHEMA

MODEL_FOLDER = Path("models")
FRESH = timedelta(minutes=30)  # never forecast from an old snapshot
MEMORY_HOURS = 9 * 24  # the table looks back a week
FORECAST = {
    "issued_at": SCHEMA["known_at"],
    "valid_at": SCHEMA["valid_at"],
    "forecast": pl.Float64,
    "low_80": pl.Float64,
    "high_80": pl.Float64,
    "low_95": pl.Float64,
    "high_95": pl.Float64,
    "model": pl.String,
}


def steps_ahead() -> pl.Expr:
    """Number of half-hours from the first one after the issue time, from 0 to 95."""
    first = pl.col("issued_at").dt.offset_by("30m").dt.offset_by("-1us").dt.truncate("30m")
    return ((pl.col("valid_at") - first).dt.total_minutes() // 30).alias("step")


@dataclass
class LiveModel:
    name: str
    trained_until: datetime
    hybrid: Hybrid
    offsets: dict[str, list[float]]  # range ends minus the forecast, for each step

    def save(self, folder: Path) -> Path:
        blocks = {
            str(key): {name: np.asarray(value).tolist() for name, value in fit.items()}
            for key, fit in self.hybrid.linear.blocks.items()
        }
        content = {
            "name": self.name,
            "trained_until": self.trained_until.isoformat(),
            "inputs": self.hybrid.inputs,
            "linear": blocks,
            "log": self.hybrid.linear.log,
            "trees": self.hybrid.trees.model_to_string(),
            "offsets": self.offsets,
        }
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}.json.gz"
        # A fixed timestamp makes the same model give the same file.
        path.write_bytes(gzip.compress(json.dumps(content).encode(), mtime=0))
        return path

    @classmethod
    def load(cls, path: Path) -> "LiveModel":
        content = json.loads(gzip.decompress(path.read_bytes()))
        blocks = {
            int(key): {name: np.array(value) for name, value in fit.items()}
            for key, fit in content["linear"].items()
        }
        trees = lgb.Booster(model_str=content["trees"])
        return cls(
            content["name"],
            datetime.fromisoformat(content["trained_until"]),
            Hybrid(content["inputs"], Linear(blocks, content.get("log", False)), trees),
            content["offsets"],
        )


def newest_model(folder: Path) -> LiveModel:
    paths = sorted(folder.glob("*.json.gz"))
    if not paths:
        raise FileNotFoundError(f"No model in {folder}")
    return LiveModel.load(paths[-1])


def train(
    table: pl.DataFrame, errors: pl.DataFrame, when: datetime, rounds: int = 400
) -> LiveModel:
    """Fit on every outcome known at `when`.

    `errors` are the model's errors in the rolling backtest (step, error). They set the ranges.
    """
    rows = training_rows(table, when)
    steps = pl.DataFrame({"step": range(STEPS)}, schema={"step": pl.Int16})
    offsets = {}
    for level, (low, high) in zip(LEVELS, fixed(errors, steps), strict=True):
        offsets[f"low_{level * 100:.0f}"] = low.tolist()
        offsets[f"high_{level * 100:.0f}"] = high.tolist()
    return LiveModel(
        f"hybrid-{when:%Y-%m-%d}", rows["target_known_at"].max(), fit_hybrid(rows, rounds), offsets
    )


def forecast(model: LiveModel, snapshots: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """Forecast from the newest snapshot, for periods that have not started at `now`."""
    issued_at = snapshots["collected_at"].max()
    if issued_at is None or not timedelta(0) <= now - issued_at <= FRESH:
        raise ValueError(f"No snapshot from the last {FRESH}: newest is {issued_at}")
    table = build(snapshots, [issued_at])
    point = model.hybrid.predict(table)
    if not np.isfinite(point).all():
        raise ValueError("The model gave a forecast that is not a number")
    steps = table["step"].to_numpy()
    ends = {
        name: np.maximum(point + np.array(offset)[steps], 0)
        for name, offset in model.offsets.items()
    }
    return (
        table.select("valid_at", issued_at="origin")
        .with_columns(forecast=np.maximum(point, 0), model=pl.lit(model.name), **ends)
        .filter(pl.col("valid_at") > now)
        .select(pl.col(name).cast(dtype) for name, dtype in FORECAST.items())
    )


def issue(root: Path, folder: Path, now: datetime) -> Path:
    """Save a forecast. Files are named by issue time and never replaced."""
    result = forecast(newest_model(folder), store.recent(root, now, MEMORY_HOURS), now)
    path = store.forecast_path(root, result["issued_at"][0])
    if path.exists():
        raise FileExistsError(f"{path} was already issued")
    return store.write(result, path, FORECAST)
