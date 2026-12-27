import json
import shutil
import subprocess
from datetime import UTC, date, datetime, timedelta
from importlib.resources import files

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
    main = content["cases"][0]
    assert main["name"] == schedule.MAIN
    assert main["against_right_away"][0] == round(40 * (main["days"] - 1) / main["days"], 1)


def test_locked_period_is_refused():
    points, actual = world()
    late = points.with_columns(pl.col("origin").dt.offset_by("2y"))
    with pytest.raises(ValueError, match="reserved"):
        schedule.run(late, actual)
    assert late["origin"].max() >= HOLDOUT


def run_page_code(expression, value):
    code = files("gridcast").joinpath("pages", "schedule.js").read_text(encoding="utf-8")
    code += f"\nconst input = {json.dumps(value)};\nconsole.log(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-"], input=code, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


@needs_node
def test_the_page_chooses_the_same_hours():
    rng = np.random.default_rng(3)
    cases = [
        (rng.integers(20, 60, size).astype(float).tolist(), int(rng.integers(1, size + 1)), block)
        for size in rng.integers(1, 97, 150).tolist()
        for block in (False, True)
    ]
    chosen = run_page_code("input.map(c => choose(...c))", cases)
    assert chosen == [schedule.choose(*case).tolist() for case in cases]


@needs_node
def test_the_page_plans_only_whole_half_hours_in_time():
    half = 1_800_000
    points = [{"at": i * half, "value": v} for i, v in enumerate([90, 50, 10, 80, 20, 5])]
    # 9 kWh at 7 kW takes three half-hours, the last of them for 2 kWh. The first and last
    # points are out of reach.
    result = run_page_code("plan(input, 1, 5 * 1800e3, 9, 7, false)", points)
    assert result["spells"] == [
        {"start": half, "end": 3 * half},
        {"start": 4 * half, "end": 5 * half},
    ]
    assert result["kg"] == pytest.approx((3.5 * 50 + 3.5 * 10 + 2 * 20) / 1000)
    assert result["now"] == pytest.approx((3.5 * 50 + 3.5 * 10 + 2 * 80) / 1000)
    assert run_page_code("plan(input, 1, 5 * 1800e3, 15, 7, false)", points) is None


def test_live_nights_use_a_forecast_made_before_plugging_in():
    start = datetime(2026, 12, 24, 18, tzinfo=UTC)
    times = [start + i * HALF for i in range(26)]
    actual = pl.DataFrame({"valid_at": times, "actual": [100.0] * 8 + [50.0] * 8 + [80.0] * 10})

    def issued(at, cheap):
        values = [10.0 if t in cheap else 90.0 for t in times]
        return pl.DataFrame({"issued_at": at, "valid_at": times, "forecast": values})

    before, after = start - timedelta(minutes=59), start + timedelta(minutes=1)
    forecasts = pl.concat([issued(before, times[8:16]), issued(after, times[16:])])
    neso = pl.DataFrame(
        {"series": "carbon_forecast", "known_at": before, "valid_at": times, "value": 70.0}
    )
    usual = [1.0 if 8 <= s < 16 else 9.0 for s in range(48)]  # 04:00 to 08:00
    end = times[-1] + HALF
    assert schedule.live(forecasts, neso, actual, usual, end - HALF) is None
    [night] = schedule.live(forecasts, neso, actual, usual, end)["nights"]
    assert night["issued_at"] == before
    assert (night["right away"], night["GridCast"], night["NESO"]) == (100, 50, 100)
    # Six of the timer's half-hours fall before 07:00, so it fills up from the start.
    assert night["timer"] == (6 * 80 + 2 * 100) / 8
    stale = schedule.live(issued(start - timedelta(hours=4), []), neso, actual, usual, end)
    assert stale is None
    assert "No night" in schedule.live_report(stale)
