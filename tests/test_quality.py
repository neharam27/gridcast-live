from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from gridcast import cli, store
from gridcast.quality import bad_values, check_live, clean, missing
from gridcast.schema import frame

NOW = datetime(2026, 12, 23, 6, 0, tzinfo=UTC)
HALF = timedelta(minutes=30)


def row(series, value, valid_at=NOW, known_at=None):
    known_at = known_at or valid_at + HALF
    return {
        "source": "s",
        "series": series,
        "valid_at": valid_at,
        "value": float(value),
        "known_at": known_at,
        "known_at_kind": "published",
        "collected_at": known_at,
    }


@pytest.mark.parametrize(
    "series, good, bad",
    [
        ("carbon_actual", [1, 303], [0, 900]),
        ("demand_forecast", [13_000], [0]),
        ("fuelhh_coal", [0], [-5]),
        ("fuelhh_intfr", [-2072, 0], [-9000]),
        ("fuelhh_ps", [-2480], [-9000]),
        ("wind_speed_100m@london", [0, 127], [-1, 400]),
        ("temperature_2m@london", [-13.6], [60]),
    ],
)
def test_range_limits(series, good, bad):
    # Kept apart in time, and coal needs company so its zero is not an outage.
    values = [(v, False) for v in good] + [(v, True) for v in bad]
    rows = [row(series, v, NOW + i * timedelta(days=1)) for i, (v, _) in enumerate(values)]
    if series.startswith("fuelhh"):
        rows += [row("fuelhh_ccgt", 9000, r["valid_at"]) for r in rows]
    found = bad_values(frame(rows)).filter(pl.col("check") == "range")
    assert found["value"].to_list() == [v for v, is_bad in values if is_bad]


def generation(totals, start=NOW):
    rows = []
    for i, total in enumerate(totals):
        at = start + i * HALF
        rows += [row("fuelhh_ccgt", total * 0.7, at), row("fuelhh_wind", total * 0.3, at)]
        rows.append(row("fuelhh_intfr", 1000, at))
    return frame(rows)


def flagged(data):
    times = bad_values(data)["valid_at"].unique().sort()
    return [round((t - NOW) / HALF) for t in times]


def test_outage_flags_zeros_and_the_blended_half_hours_beside_them():
    data = generation([20_000, 19_500, 3_000, 0, 0, 9_000, 19_000, 18_500])
    assert flagged(data) == [2, 3, 4, 5]
    assert clean(data).height == 4 * 3  # interconnectors in those periods go too


def by_fuel(*periods):
    names = ("nuclear", "biomass", "wind", "ccgt")
    return frame(
        [
            row(f"fuelhh_{name}", value, NOW + i * HALF)
            for i, period in enumerate(periods)
            for name, value in zip(names, period, strict=True)
        ]
    )


def test_one_lost_reading_in_six_is_caught_because_every_fuel_falls():
    normal = (4000, 2400, 8000, 7000)
    assert flagged(by_fuel(normal, [v * 5 / 6 for v in normal], normal)) == [1]


def test_a_real_fall_in_some_fuels_is_kept():
    # A reactor trips while wind drops; biomass and gas carry on.
    assert flagged(by_fuel((4000, 2400, 8000, 7000), (3300, 2400, 6500, 7200))) == []


def test_ordinary_ramps_are_not_outages():
    assert flagged(generation([30_000, 27_000, 24_000, 21_000, 18_000, 15_500])) == []


def test_a_lasting_drop_is_accepted_after_the_memory_expires():
    assert flagged(generation([20_000] + [10_000] * 12)) == [1, 2, 3, 4, 5, 6]


def test_checks_never_depend_on_later_readings():
    data = generation([20_000, 19_500, 3_000, 0, 9_000, 19_000, 18_500])
    everything = flagged(data)
    for i in range(7):
        so_far = data.filter(pl.col("valid_at") <= NOW + i * HALF)
        assert flagged(so_far) == [f for f in everything if f <= i]


def test_missing_lists_each_absent_half_hour():
    data = frame([row("carbon_actual", 50, NOW), row("carbon_actual", 50, NOW + 2 * HALF)])
    gaps = missing(data, NOW, NOW + 3 * HALF)
    assert gaps.filter(pl.col("series") == "carbon_actual")["valid_at"].to_list() == [NOW + HALF]
    assert gaps.filter(pl.col("series") == "fuelhh_wind").height == 3


def snapshot(now=NOW, periods=96, **overrides):
    rows = [row("carbon_forecast", 70, now + (i + 1) * HALF, now) for i in range(periods)]
    latest = {
        "carbon_actual": (75, now - HALF, now),
        "fuelinst_ccgt": (9000, now - timedelta(minutes=5), now),
        "wind_forecast": (8000, now + HALF, now - timedelta(hours=2)),
        "demand_forecast": (25_000, now + HALF, now - timedelta(minutes=15)),
        "wind_speed_100m@london": (20, now + HALF, now),
    } | overrides
    return frame(rows + [row(name, *args) for name, args in latest.items() if args])


def test_healthy_snapshot_has_no_issues():
    assert check_live(snapshot(), NOW) == []


@pytest.mark.parametrize(
    "data, text, fatal",
    [
        (snapshot(periods=0), "not saved", True),
        (snapshot(periods=40), "only 40 periods", False),
        (snapshot(carbon_actual=(75, NOW - timedelta(hours=9), NOW)), "9.0h old", False),
        (snapshot(carbon_actual=None), "carbon_actual: no data", False),
        (snapshot(demand_forecast=(0, NOW + HALF, NOW)), "bad readings", False),
        (
            pl.concat([snapshot(), snapshot(NOW - timedelta(hours=5))]),
            "logging gap: 5.0h",
            False,
        ),
    ],
)
def test_live_problems_are_reported(data, text, fatal):
    issues = check_live(data, NOW)
    assert [(text in i.message, i.fatal) for i in issues] == [(True, fatal)]


@pytest.mark.parametrize("periods, code", [(96, 0), (0, 1)])
def test_live_command_fails_only_when_the_forecast_is_lost(tmp_path, monkeypatch, periods, code):
    now = datetime.now(UTC).replace(microsecond=0)
    summary = tmp_path / "summary.md"
    store.write(snapshot(now, periods, carbon_actual=None), store.live_path(tmp_path, "neso", now))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr("sys.argv", ["gridcast", "--data", str(tmp_path), "check", "--live"])
    assert cli.main() == code
    assert "carbon_actual: no data" in summary.read_text()
