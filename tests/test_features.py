import random
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from gridcast.features import build, origins, training_rows
from gridcast.schema import SCHEMA, frame

ORIGIN = datetime(2026, 7, 1, 12, tzinfo=UTC)
HALF = timedelta(minutes=30)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
OUTCOME = ["target", "target_known_at"]


def row(series, value, valid_at, known_at):
    return {
        "source": "s",
        "series": series,
        "valid_at": valid_at,
        "value": float(value),
        "known_at": known_at,
        "known_at_kind": "published",
        "collected_at": known_at,
    }


def carbon(value, valid_at):
    return row("carbon_actual", value, valid_at, valid_at + 2 * HALF)


def world(seed=0):
    """Ten days of every series, with several versions of each forecast."""
    rng = random.Random(seed)
    rows = []
    for i in range(-7 * 48, 3 * 48):
        at = ORIGIN + i * HALF
        rows.append(carbon(rng.randint(50, 250), at))
        for fuel in ("wind", "ccgt", "nuclear", "biomass", "coal", "intfr", "intnsl"):
            rows.append(row(f"fuelhh_{fuel}", rng.randint(2000, 2100), at, at + HALF))
        for lead in (3, 20, 45):
            issued = at - timedelta(hours=lead, minutes=rng.randint(0, 59))
            rows.append(row("demand_forecast", rng.randint(20_000, 30_000), at, issued))
            if at.minute == 0:
                rows.append(row("wind_forecast", rng.randint(1_000, 9_000), at, issued))
                rows.append(row("wind_speed_100m@hornsea", rng.randint(5, 60), at, issued))
                rows.append(row("shortwave_radiation@london", rng.randint(0, 800), at, issued))
    return frame(rows)


@pytest.mark.parametrize("minutes", [0, 38, 360, 1111])
def test_inputs_are_identical_when_the_future_does_not_exist(minutes):
    origin = ORIGIN + timedelta(minutes=minutes)
    data = world()
    complete = build(data, [origin]).drop(OUTCOME)
    truncated = build(data.filter(pl.col("known_at") <= origin), [origin]).drop(OUTCOME)
    assert complete.equals(truncated)
    for name in ("carbon_last", "gen_wind", "demand_forecast", "wind_speed_100m_hornsea"):
        assert complete[name].null_count() < complete.height  # the check is not vacuous


def test_building_many_issue_times_matches_building_each_alone():
    data = world()
    times = [ORIGIN, ORIGIN + 6 * HOUR, ORIGIN + DAY]
    together = build(data, times)
    assert together.equals(pl.concat([build(data, [t]) for t in times]))
    assert together.height == 3 * 96


def test_first_period_is_the_next_to_start():
    assert build(world(), [ORIGIN], 2)["valid_at"].to_list() == [ORIGIN, ORIGIN + HALF]
    late = build(world(), [ORIGIN + timedelta(minutes=1)], 1)
    assert late["valid_at"].to_list() == [ORIGIN + HALF]


def test_newest_known_forecast_version_is_used():
    rows = [
        row("wind_forecast", 1000, ORIGIN, ORIGIN - 9 * HOUR),
        row("wind_forecast", 2000, ORIGIN, ORIGIN - 3 * HOUR),
        row("wind_forecast", 3000, ORIGIN, ORIGIN + timedelta(minutes=1)),
    ]
    # Hourly forecasts cover both half-hours.
    assert build(frame(rows), [ORIGIN], 3)["wind_forecast"].to_list() == [2000, 2000, None]


def test_same_time_steps_back_a_day_when_yesterday_is_not_known():
    rows = [carbon(100 + d, ORIGIN + 23 * HOUR - d * DAY) for d in (1, 2)]
    rows += [carbon(200 + d, ORIGIN - d * DAY) for d in (0, 1, 2)]
    table = build(frame(rows), [ORIGIN]).select("step", "carbon_same_time")
    known = dict(table.iter_rows())
    assert known[0] == 201  # yesterday
    assert known[46] == 101  # yesterday 11:00, known at 12:00
    assert known[48] == 201  # today 12:00 has not happened, so yesterday again


def test_last_carbon_and_its_age():
    rows = [carbon(80, ORIGIN - HOUR), carbon(60, ORIGIN - 3 * HOUR), carbon(999, ORIGIN - HALF)]
    table = build(frame(rows), [ORIGIN], 1)
    assert table.select("carbon_last", "carbon_last_age", "carbon_day_mean").row(0) == (80, 1, 70)


def test_radiation_is_taken_from_the_end_of_the_hour():
    at = ORIGIN + HOUR
    rows = [
        row("shortwave_radiation@london", 400, at, ORIGIN - DAY),
        row("temperature_2m@london", 20, at, ORIGIN - DAY),
    ]
    table = build(frame(rows), [ORIGIN], 4)
    assert table["shortwave_radiation_london"].to_list() == [400, 400, None, None]
    assert table["temperature_2m_london"].to_list() == [None, None, 20, 20]


def test_half_hourly_and_five_minute_generation_agree():
    fuels = {"wind": 6000, "ccgt": 9000, "nuclear": 4000, "biomass": 2000, "intfr": -500}
    fuels["intnsl"] = 1400
    start = ORIGIN - HALF
    hourly = [row(f"fuelhh_{f}", v, start, ORIGIN) for f, v in fuels.items()]
    minutes = []
    for f, v in fuels.items():
        for i in range(-6, 6):  # the half-hour before is lower and must not count
            at = start + i * timedelta(minutes=5)
            value = v * 0.95 if i < 0 else v + (i - 2.5) * 10
            minutes.append(row(f"fuelinst_{f}", value, at, at + timedelta(minutes=5)))
    columns = ["gen_wind", "gen_gas", "gen_nuclear", "gen_biomass", "gen_imports"]
    expected = (6000, 9000, 4000, 2000, 900)
    for rows in (hourly, minutes):
        found = build(frame(rows), [ORIGIN], 1).select(columns).row(0)
        assert found == pytest.approx(expected)


def test_bad_readings_never_reach_the_table():
    rows = [
        row("demand_forecast", 25_000, ORIGIN, ORIGIN - 9 * HOUR),
        row("demand_forecast", 0, ORIGIN, ORIGIN - HOUR),
    ]
    assert build(frame(rows), [ORIGIN], 1)["demand_forecast"].to_list() == [25_000]


def test_calendar_uses_british_local_time():
    winter = datetime(2026, 1, 5, 12, tzinfo=UTC)
    table = build(frame([carbon(100, ORIGIN)]), [winter, ORIGIN], 2)
    assert table["local_hour"].to_list() == [12, 12.5, 13, 13.5]
    assert table["weekday"].to_list() == [1, 1, 3, 3]


def test_training_rows_need_a_known_outcome():
    table = build(world(), [ORIGIN])
    assert training_rows(table, ORIGIN).is_empty()
    # The outcome of a period is known an hour after it starts.
    assert training_rows(table, ORIGIN + 3 * HOUR)["step"].to_list() == [0, 1, 2, 3, 4]


def test_columns_do_not_depend_on_which_series_are_present():
    empty = build(pl.DataFrame(schema=SCHEMA), [ORIGIN])
    assert empty.schema == build(world(), [ORIGIN]).schema
    assert empty.height == 96


def test_origins_are_every_six_hours():
    times = origins(datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 7, 3, tzinfo=UTC))
    assert [t.hour for t in times] == [0, 6, 12, 18] * 2


def test_holidays_count_as_sundays_in_local_time():
    # Christmas Eve 2025 is a Wednesday and Christmas Day a Thursday.
    evening = datetime(2025, 12, 24, 23, tzinfo=UTC)
    table = build(world(), [evening], 4)
    assert table["weekday"].to_list() == [3, 3, 7, 7]
    assert table["festive"].to_list() == [1] * 4
    # In summer time, Monday 25 August 2025 starts at 23:00 UTC on the day before.
    table = build(world(), [datetime(2025, 8, 25, 22, tzinfo=UTC)], 4)
    assert table["weekday"].to_list() == [7, 7, 2, 2]
    assert table["festive"].to_list() == [0] * 4
