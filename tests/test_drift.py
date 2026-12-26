from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import drift
from gridcast.backtest import HOLDOUT

START = datetime(2025, 1, 1, tzinfo=UTC)
HALF = timedelta(minutes=30)
DAY = timedelta(days=1)


def table(days, error, start=START):
    """Forecasts every six hours whose error on each valid day is error(day number)."""
    origins = [start + timedelta(hours=6 * i) for i in range(4 * days)]
    rows = []
    for origin in origins:
        for step in range(96):
            valid = origin + step * HALF
            rows.append((origin, step, valid, 100.0, 100.0 + error((valid - start).days)))
    points = pl.DataFrame(
        rows, schema=["origin", "step", "valid_at", "target", "point"], orient="row"
    )
    known = points.select("origin", "step", target_known_at=pl.col("valid_at") + 2 * HALF)
    return points, known


def test_a_day_counts_only_with_every_distance_ahead():
    points, known = table(5, float)
    days = drift.daily(drift.errors_of(points, known))
    # The first day has no forecasts from two days before, and the sixth has no recent ones.
    assert days["day"].to_list() == [START + i * DAY for i in range(1, 5)]
    assert days["error"].to_list() == [1, 2, 3, 4]
    assert (days["known"] == days["day"] + DAY + HALF).all()


def test_blocks_weigh_the_same_however_many_forecasts_they_have():
    times = [START + i * HALF for i in range(48)]
    rows = [(t, block, 8.0 if block == 0 else 0.0) for t in times for block in range(8)]
    rows += [(t, 0, 8.0) for t in times] * 5
    data = pl.DataFrame(rows, schema=["valid_at", "block", "error"], orient="row")
    assert drift.daily(data)["error"].to_list() == [1.0]


@pytest.mark.parametrize("sign", [1, -1])
def test_window_alarm_starts_at_the_limit_and_ends_under_half(sign):
    errors = sign * np.array([0, 0, 10, 10, 10, 4, 0, 0, 0.0])
    # Averages of two days: 0, 5, 10, 10, 7, 2, 0, 0
    state = drift.watch(errors, "window", 2, 8)[0]
    assert (sign * state).tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]


def test_running_total_adds_up_small_leans_and_recovers():
    errors = np.array([6.0] * 6 + [0.0] * 6)
    # Totals beyond an allowance of 5: 1, 2, 3, 3 (capped), 3, 3, then down to 0
    assert drift.watch(errors, "cusum", 5, 3)[0].tolist() == [0, 0, 1, 1, 1, 1] + [0] * 6


def test_alarm_uses_only_earlier_days():
    errors = np.random.default_rng(0).normal(0, 10, 200)
    for kind, size in drift.ALARMS.values():
        full = drift.watch(errors, kind, size, 6)[0]
        assert (drift.watch(errors[:120], kind, size, 6)[0] == full[:120]).all()


def test_starts_count_alarms_and_changes_of_direction():
    state = np.array([[1, 1, 0, 1, -1, -1, 0]], dtype=np.int8)
    assert drift.starts(state).tolist() == [[True, False, False, True, True, False, False]]


def test_limits_give_one_false_alarm_a_year(monkeypatch):
    monkeypatch.setattr(drift, "YEARS", 200)
    rng = np.random.default_rng(1)
    # A steady lean within each month is removed before the years are simulated.
    days = pl.DataFrame({"day": [START + i * DAY for i in range(365)]}).with_columns(
        error=pl.Series(rng.normal(0, 8, 365)) + 5 * pl.col("day").dt.month()
    )
    alarms = drift.tune(days)
    assert alarms["false"].to_numpy() == pytest.approx(1, abs=0.1)
    assert (alarms["delay_20"] < alarms["delay_10"]).all()
    assert (alarms["delay_10"] < alarms["delay_5"]).all()
    assert alarms["delay_10"].is_sorted()


def test_corrections_know_only_published_days():
    points, known = table(60, lambda day: 20.0 if day >= 40 else 0.0)
    rows = drift.errors_of(points, known)
    days = drift.daily(rows)
    state = drift.watch(days["error"].to_numpy(), "window", 7, 8)[0]
    result = drift.at_issue(rows, days, state)
    before = result.filter(pl.col("origin") <= START + 41 * DAY)
    assert (before["mean_7"] == 0).all()  # day 40 is complete only after midnight
    after = result.filter(pl.col("origin") == START + 41 * DAY + timedelta(hours=6))
    assert after["mean_7"].unique().to_list() == pytest.approx([20 / 7])
    assert after["alarm"].unique().to_list() == [0]
    fixed = drift.fixed_points(result).filter(pl.col("origin") == START + 50 * DAY)
    assert fixed["always, 7 days, 100%"].unique().to_list() == pytest.approx([100])
    assert fixed["always, 7 days, 50%"].unique().to_list() == pytest.approx([110])
    assert fixed["alarm only, 7 days, 100%"].unique().to_list() == pytest.approx([100])


def test_locked_period_is_refused():
    points, known = table(2, float, start=HOLDOUT - DAY)
    with pytest.raises(ValueError, match="reserved"):
        drift.errors_of(points, known)
    rows = drift.errors_of(*table(1, float, start=HOLDOUT - DAY))
    assert rows["valid_at"].max() < HOLDOUT


def pairs(start, days, error, model):
    """Scored live forecasts, one an hour, as `scoreboard.pairs` returns them."""
    rows = [
        (
            start + i * 2 * HALF,
            start + (2 * i + step + 1) * HALF,
            step // 12 * 6,
            100 + error,
            model,
        )
        for i in range(24 * days)
        for step in range(96)
    ]
    names = ["issued_at", "valid_at", "hours_ahead", "forecast", "model"]
    return pl.DataFrame(rows, schema=names, orient="row").with_columns(actual=pl.lit(100.0))


SETUP = {"kind": "cusum", "size": 5, "limit": 40}


def test_live_check_waits_for_a_full_day_then_rings():
    start = START + timedelta(hours=7)
    rows = pairs(start, 12, -20.0, "b")
    waiting = drift.live(rows, SETUP, START + 3 * DAY + 2 * HALF)
    assert waiting["alarm"] is None
    assert waiting["ready"] == START + 3 * DAY + timedelta(hours=3)
    assert "starts at 2025-01-04 03:00" in drift.live_report(waiting)
    first = drift.live(rows, SETUP, waiting["ready"])
    assert [(d["day"], d["error"], d["alarm"]) for d in first["days"]] == [
        (START + 2 * DAY, -20, 0)
    ]
    # 15 a day beyond the allowance reaches 40 on the third day.
    later = drift.live(rows, SETUP, waiting["ready"] + 2 * DAY)
    assert later["alarm"] == -1
    assert "too low" in drift.live_report(later)


def test_live_check_starts_afresh_with_a_new_model():
    old, new = pairs(START, 9, 50.0, "a"), pairs(START + 9 * DAY, 5, 0.0, "b")
    result = drift.live(pl.concat([old, new]), SETUP, START + 13 * DAY)
    assert (result["model"], result["since"], result["alarm"]) == ("b", START + 9 * DAY, 0)
    assert {day["error"] for day in result["days"]} == {0}


def test_live_check_with_nothing_scored():
    assert drift.live(pairs(START, 1, 0.0, "a").clear(), SETUP, START) is None
    assert "cannot" in drift.live_report(None)
    assert drift.load_setup()["kind"] in ("cusum", "window")
