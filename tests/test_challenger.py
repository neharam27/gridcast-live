from datetime import timedelta

import polars as pl
import pytest

pytest.importorskip("lightgbm")

from test_features import ORIGIN, carbon, world
from test_foundation import Repeat
from test_report import embedded
from test_scoreboard import FIRST, HALF, HOUR, ISSUED, LATE, actual, issued, theirs

from gridcast import challenger, store
from gridcast.live import FORECAST
from gridcast.report import TRIAL, write
from gridcast.schema import frame
from gridcast.scoreboard import challenge, challenge_report, load, pairs

NOW = ORIGIN + timedelta(seconds=40)


def seen(rows, at):
    """Turn rows into a live snapshot collected at `at`."""
    moment = pl.lit(at).cast(rows.schema["known_at"])
    kind = pl.lit("observed").alias("known_at_kind")
    return rows.with_columns(kind, known_at=moment, collected_at=moment)


def snapshot(at=NOW):
    recent = [carbon(100 + i, ORIGIN - 2 * HOUR + i * HALF) for i in range(3)]
    return seen(frame(recent), at)


def past():
    """Downloaded history that stops a day before the snapshot."""
    return world().filter(pl.col("valid_at") < ORIGIN - 24 * HOUR)


def test_forecast_joins_history_to_the_newest_snapshot():
    result = challenger.forecast(Repeat(), pl.concat([past(), snapshot()]), NOW)
    assert result.schema == pl.Schema(FORECAST)
    assert result.height == 96
    assert result["valid_at"].min() == ORIGIN + HALF
    assert (result["issued_at"] == NOW).all()
    # The last reading (102) is for 11:00, so the first forecast is three half-hours later.
    assert result["forecast"][0] == 102 + 2
    assert (result["low_95"] <= result["low_80"]).all()


def test_periods_that_have_started_are_left_out():
    result = challenger.forecast(Repeat(), snapshot(), NOW + timedelta(minutes=29, seconds=40))
    assert result["valid_at"].min() == ORIGIN + 2 * HALF


def test_history_alone_or_an_old_snapshot_is_refused():
    with pytest.raises(ValueError, match="No snapshot"):
        challenger.forecast(Repeat(), past(), NOW)
    with pytest.raises(ValueError, match="No snapshot"):
        challenger.forecast(Repeat(), snapshot(), NOW + 2 * HOUR)


def test_issue_saves_once_apart_from_the_main_forecast(tmp_path):
    root, history = tmp_path / "store", tmp_path / "past"
    store.write(snapshot(), store.live_path(root, "neso", NOW))
    day = ORIGIN - timedelta(days=2)
    store.write(past(), store.history_path(history, "neso_actual", day, day + 24 * HOUR))
    path = challenger.issue(root, history, NOW, Repeat())
    assert path == root / "challengers" / "chronos-3-small" / "2026-07-01" / "120040.parquet"
    assert store.forecast_files(root) == []
    with pytest.raises(FileExistsError):
        challenger.issue(root, history, NOW, Repeat())


def test_old_history_is_trimmed(tmp_path):
    paths = []
    for age in (60, 46, 44, 2):
        day = NOW.replace(hour=0, minute=0, second=0) - timedelta(days=age)
        path = store.history_path(tmp_path, "neso_actual", day, day + 24 * HOUR)
        paths.append(store.write(past(), path))
    challenger.trim(tmp_path, NOW)
    assert [path.exists() for path in paths] == [False, False, True, True]


def test_challenger_is_scored_on_the_same_rows_as_the_others(tmp_path):
    later = ISSUED + HOUR
    valid = FIRST + 4 * HALF
    data = frame([theirs(130, valid), theirs(140, valid, later), actual(115, valid)])
    store.write(data, store.live_path(tmp_path, "neso", ISSUED))
    for at in (ISSUED, later):
        store.write(issued(at, 100.0), store.forecast_path(tmp_path, at), FORECAST)
    rows = load(tmp_path, LATE)
    assert rows.height == 2
    assert challenge(rows, tmp_path, TRIAL) is None
    assert "No forecast on trial" in challenge_report(None)

    # Chronos-3 joined an hour later, so only that forecast counts, for every model.
    path = store.forecast_path(tmp_path, later, "chronos-3-small")
    store.write(issued(later, 112.0), path, FORECAST)
    result = challenge(rows, tmp_path, TRIAL)
    assert result["all"] == {"GridCast": 15, "NESO": 25, "Chronos-3": 3, "count": 1}
    assert result["held_80"] == {"Chronos-3": 1}

    path = store.forecast_path(tmp_path, later, "combination")
    store.write(issued(later, 104.0), path, FORECAST)
    result = challenge(rows, tmp_path, TRIAL)
    assert result["all"]["Combination"] == 11
    assert result["held_80"] == {"Chronos-3": 1, "Combination": 0}
    assert "| All | 15.0 | 25.0 | 3.0 | 11.0 | 1 |" in challenge_report(result)

    page = embedded(write(tmp_path, tmp_path / "site", later + HOUR).read_text(encoding="utf-8"))
    assert page["challenge"]["all"]["Chronos-3"] == 3
    assert len(page["challenger"]) == 96
    assert (
        embedded(write(tmp_path, tmp_path / "site", LATE).read_text(encoding="utf-8"))["challenger"]
        == []
    )  # too old to show beside current forecasts


def test_scoring_ignores_the_challenger_for_the_main_table(tmp_path):
    data = frame([theirs(130), actual(115)])
    assert pairs(issued(), data, LATE).height == 1
