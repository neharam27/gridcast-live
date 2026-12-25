from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from test_report import embedded

from gridcast import live, store
from gridcast.features import build, origins
from gridcast.report import write
from gridcast.schema import frame

NOW = datetime(2026, 7, 10, 12, 0, 40, tzinfo=UTC)
HALF = timedelta(minutes=30)
HOUR = timedelta(hours=1)


def row(series, value, valid_at, known_at, collected_at):
    return {
        "source": "s",
        "series": series,
        "valid_at": valid_at,
        "value": float(value),
        "known_at": known_at,
        "known_at_kind": "published",
        "collected_at": collected_at,
    }


def history(days=20):
    start = NOW.replace(minute=0, second=0) - timedelta(days=days)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(days * 48):
        at = start + i * HALF
        value = 150 + 50 * np.sin(2 * np.pi * i / 48) + rng.normal(0, 4)
        rows.append(row("carbon_actual", value, at, at + HOUR, at + HOUR))
    return frame(rows)


@pytest.fixture(scope="module")
def model():
    table = build(history(), origins(NOW - timedelta(days=12), NOW - timedelta(days=2)))
    rng = np.random.default_rng(1)
    errors = pl.DataFrame({"step": list(range(96)) * 50, "error": rng.normal(0, 10, 4800)})
    return live.train(table, errors, NOW - timedelta(days=1), rounds=20)


def snapshot(at=NOW):
    """The past week as one live snapshot, with everything first seen at `at`."""
    rows = history().filter(pl.col("valid_at") > at - timedelta(days=8))
    moment = pl.lit(at).cast(rows.schema["known_at"])
    return rows.filter(pl.col("known_at") <= at).with_columns(known_at=moment, collected_at=moment)


def test_saved_model_gives_the_same_forecast(model, tmp_path):
    path = model.save(tmp_path)
    loaded = live.newest_model(tmp_path)
    before, after = (live.forecast(m, snapshot(), NOW) for m in (model, loaded))
    assert before.equals(after)
    assert loaded.trained_until == model.trained_until <= NOW - timedelta(days=1)
    assert loaded.save(tmp_path / "again").read_bytes() == path.read_bytes()


def test_forecast_covers_only_the_future(model):
    later = NOW + timedelta(minutes=1)
    result = live.forecast(model, snapshot(), later)
    assert result.height == 96
    assert result["valid_at"].min() == NOW.replace(minute=30, second=0)
    assert (result["issued_at"] == NOW).all()
    # Slow runs lose periods that have started, rather than "forecasting" them.
    slow = live.forecast(model, snapshot(), NOW + timedelta(minutes=29, seconds=40))
    assert slow["valid_at"].min() == NOW.replace(hour=13, minute=0, second=0)


def test_forecast_is_sensible_and_ranges_are_ordered(model):
    result = live.forecast(model, snapshot(), NOW)
    hours = result["valid_at"].dt.hour() + result["valid_at"].dt.minute() / 60
    truth = 150 + 50 * np.sin(2 * np.pi * (hours.to_numpy() - 12) / 24)
    assert np.abs(result["forecast"].to_numpy() - truth).mean() < 15
    order = ["low_95", "low_80", "forecast", "high_80", "high_95"]
    assert (np.diff(result.select(order).to_numpy(), axis=1) >= 0).all()


@pytest.mark.parametrize("delay", [timedelta(hours=2), -timedelta(minutes=5)])
def test_old_or_future_snapshots_are_refused(model, delay):
    with pytest.raises(ValueError, match="No snapshot"):
        live.forecast(model, snapshot(), NOW + delay)


def test_issue_saves_once_and_shows_on_the_page(model, tmp_path):
    model.save(tmp_path / "models")
    root = tmp_path / "data"
    store.write(snapshot(), store.live_path(root, "neso", NOW))
    path = live.issue(root, tmp_path / "models", NOW)
    assert path == store.forecast_path(root, NOW)
    saved = path.read_bytes()
    with pytest.raises(FileExistsError):
        live.issue(root, tmp_path / "models", NOW)
    assert path.read_bytes() == saved

    summary = embedded(write(root, tmp_path / "site", NOW).read_text(encoding="utf-8"))
    assert summary["issued_count"] == 1
    assert summary["scores"] is None  # nothing has happened yet
    assert len(summary["issued"]) == 96
    assert summary["issued_at"] == NOW.isoformat()


def test_missing_model_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        live.newest_model(tmp_path)
