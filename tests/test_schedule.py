from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import schedule
from gridcast.backtest import HOLDOUT

HALF = timedelta(minutes=30)


def test_choose_takes_the_lowest_half_hours_or_the_lowest_run():
    values = [5, 1, 9, 2, 3, 8]
    assert schedule.choose(values, 2).tolist() == [1, 3]
    assert schedule.choose(values, 2, block=True).tolist() == [3, 4]
    assert schedule.choose([4, 4, 4], 2).tolist() == [0, 1]
    assert schedule.choose([4, 4, 4], 2, block=True).tolist() == [0, 1]
    for count in (0, 7):
        with pytest.raises(ValueError, match="Cannot choose"):
            schedule.choose(values, count)


@pytest.mark.parametrize(
    ("day", "first", "length"),
    [
        (date(2025, 1, 10), datetime(2025, 1, 10, 18, tzinfo=UTC), 26),
        (date(2025, 7, 10), datetime(2025, 7, 10, 17, tzinfo=UTC), 26),
        (date(2025, 3, 29), datetime(2025, 3, 29, 18, tzinfo=UTC), 24),  # clocks go forward
        (date(2025, 10, 25), datetime(2025, 10, 25, 17, tzinfo=UTC), 28),  # and back
    ],
)
def test_windows_follow_uk_clocks(day, first, length):
    times = schedule.window(day, schedule.CASES[schedule.MAIN])
    assert (times[0], len(times)) == (first, length)
    assert schedule.slot(times[0]) == 36
    assert schedule.slot(times[-1]) == 13


def world(days=70, start=datetime(2025, 1, 1, tzinfo=UTC)):
    """Two clean hours at 02:00 each night, except in the last weeks, when they come at 22:00."""
    times = [start + i * HALF for i in range(48 * days)]
    late = start + timedelta(days=45)
    clean = [t.hour in ((2, 3) if t < late else (22, 23)) for t in times]
    actual = pl.DataFrame({"valid_at": times, "target": np.where(clean, 20.0, 100.0)})
    lookup = dict(actual.iter_rows())
    rows = [
        (origin, origin + s * HALF, lookup.get(origin + s * HALF))
        for origin in (start + timedelta(days=31, hours=6 * i) for i in range(4 * (days - 33)))
        for s in range(96)
    ]
    points = pl.DataFrame(rows, schema=["origin", "valid_at", "hybrid"], orient="row")
    return points.with_columns(weighted=pl.lit(50.0)), actual


def test_a_good_forecast_beats_the_timer_only_when_the_pattern_changes():
    rows = schedule.run(*world()).filter(pl.col("case") == schedule.MAIN)
    early = rows.filter(pl.col("origin") < datetime(2025, 2, 14, tzinfo=UTC))
    # From March the timer has seen the new pattern too.
    late = rows.filter(
        pl.col("origin").is_between(
            datetime(2025, 2, 16, tzinfo=UTC), datetime(2025, 2, 28, tzinfo=UTC)
        )
    )
    assert early.height > 5 and late.height > 5
    # Four clean half-hours of the eight needed.
    assert set(early["GridCast"]) == set(early["timer"]) == set(early["best possible"]) == {60}
    assert set(late["GridCast"]) == set(late["best possible"]) == {60}
    assert set(late["timer"]) == {100}
    assert set(rows["right away"]) == {100}
    assert set(rows["combination"]) == {100}  # a flat forecast starts right away


def test_the_timer_learns_only_from_earlier_months():
    points, actual = world()
    changed = actual.with_columns(
        target=pl.when(pl.col("valid_at") >= datetime(2025, 2, 1, tzinfo=UTC))
        .then(200 - pl.col("target"))
        .otherwise("target")
    )
    case = pl.col("case") == schedule.MAIN, pl.col("origin") < datetime(2025, 2, 14, tzinfo=UTC)
    # The timer still picks the hours that were clean in January, which are now the dirty ones.
    assert set(schedule.run(points, changed).filter(*case)["timer"]) == {140}


def test_plans_use_the_newest_forecast_made_before_plugging_in():
    points, actual = world()
    day = datetime(2025, 2, 10, 18, tzinfo=UTC)
    only = points.with_columns(
        hybrid=pl.when(pl.col("origin") == day).then("hybrid").otherwise(pl.lit(50.0))
    )
    rows = schedule.run(only, actual).filter(pl.col("case") == schedule.MAIN)
    assert rows.filter(pl.col("GridCast") == 60)["origin"].to_list() == [day]


def test_nights_with_missing_readings_are_left_out():
    points, actual = world()
    gone = datetime(2025, 2, 11, 3, tzinfo=UTC)
    nights = [
        schedule.run(points, data).filter(pl.col("case") == schedule.MAIN).height
        for data in (actual, actual.filter(pl.col("valid_at") != gone))
    ]
    assert nights[0] - nights[1] == 1


def test_report_and_setup():
    points, actual = world()
    rows = schedule.run(points, actual)
    text = schedule.report(rows)
    assert "so it beats the timer." in text
    content = schedule.setup(rows, actual)
    assert len(content["profile"]) == 48
    # The night on which the pattern changes has no clean hours, and every other cut is 40%.
    nights = content["nights"]
    assert content["against_right_away"][0] == round(40 * (nights - 1) / nights, 1)


def test_locked_period_is_refused():
    points, actual = world()
    late = points.with_columns(pl.col("origin").dt.offset_by("2y"))
    with pytest.raises(ValueError, match="reserved"):
        schedule.run(late, actual)
    assert late["origin"].max() >= HOLDOUT
