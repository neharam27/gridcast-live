from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from test_report import embedded

pytest.importorskip("lightgbm")

from gridcast import cli, store
from gridcast.live import FORECAST
from gridcast.report import write
from gridcast.schema import SCHEMA, frame
from gridcast.scoreboard import WEEKS_NEEDED, load, look_back, outcomes, pairs, report, summary

ISSUED = datetime(2026, 7, 10, 12, 0, 40, tzinfo=UTC)
FIRST = ISSUED.replace(minute=30, second=0)
HALF = timedelta(minutes=30)
HOUR = timedelta(hours=1)
LATE = ISSUED + timedelta(days=10)


def neso(series, value, valid_at, seen_at):
    return {
        "source": "neso",
        "series": series,
        "valid_at": valid_at,
        "value": float(value),
        "known_at": seen_at,
        "known_at_kind": "observed",
        "collected_at": seen_at,
    }


def issued(at=ISSUED, value=100.0, steps=96):
    first = at.replace(minute=0, second=0) + HALF
    rows = [
        {
            "issued_at": at,
            "valid_at": first + i * HALF,
            "forecast": value,
            "low_80": value - 10,
            "high_80": value + 10,
            "low_95": value - 20,
            "high_95": value + 20,
            "model": "m",
        }
        for i in range(steps)
    ]
    return pl.DataFrame(rows, schema=FORECAST)


def actual(value, valid_at=FIRST, after=HOUR):
    return neso("carbon_actual", value, valid_at, valid_at + HALF + after)


def theirs(value, valid_at=FIRST, at=ISSUED):
    return neso("carbon_forecast", value, valid_at, at)


def test_errors_are_measured_against_the_same_reading():
    rows = pairs(issued(), frame([theirs(130), actual(115)]), LATE)
    result = summary(rows)["all"]
    assert (result["ours"], result["neso"]) == (15, 15)
    assert (result["ours_bias"], result["neso_bias"]) == (-15, 15)
    assert (result["held_80"], result["held_95"], result["count"]) == (0, 1, 1)


def test_neso_forecast_must_come_from_the_same_snapshot():
    later = theirs(115, at=ISSUED + HOUR)
    assert pairs(issued(), frame([later, actual(115)]), LATE).is_empty()
    rows = pairs(issued(), frame([later, theirs(130), actual(115)]), LATE)
    assert rows["neso"].to_list() == [130]


def test_half_hours_missing_from_either_side_are_not_scored():
    data = frame([theirs(1), theirs(1, FIRST + HALF), actual(1), actual(1, FIRST + 2 * HALF)])
    assert pairs(issued(), data, LATE)["valid_at"].to_list() == [FIRST]


def test_readings_are_revised_then_frozen():
    seen = [(100, HOUR), (104, 30 * HOUR), (150, 49 * HOUR)]
    data = [actual(value, after=after) for value, after in seen]
    assert outcomes(frame(data))["actual"].to_list() == [104]
    assert outcomes(frame(data[:1]))["actual"].to_list() == [100]
    for now, final in ((FIRST + HALF + 47 * HOUR, False), (FIRST + HALF + 48 * HOUR, True)):
        rows = pairs(issued(), frame([theirs(1), *data]), now)
        assert rows["final"].to_list() == [final]


def test_impossible_readings_are_ignored():
    assert outcomes(frame([actual(100), actual(0, after=2 * HOUR)]))["actual"].to_list() == [100]


def test_only_the_first_forecast_in_an_hour_counts():
    extra = ISSUED + timedelta(minutes=20)
    after = ISSUED + HOUR
    valid = FIRST + 4 * HALF
    data = frame([*(theirs(1, valid, at) for at in (ISSUED, extra, after)), actual(1, valid)])
    forecasts = pl.concat([issued(), issued(extra), issued(after)])
    assert pairs(forecasts, data, LATE)["issued_at"].to_list() == [ISSUED, after]


def test_leads_are_grouped_in_six_hour_blocks():
    times = [FIRST + i * HALF for i in range(96)]
    rows = pairs(
        issued(), frame([*(theirs(90, t) for t in times), *(actual(100, t) for t in times)]), LATE
    )
    leads = summary(rows)["leads"]
    assert [b["hours_ahead"] for b in leads] == list(range(0, 48, 6))
    assert {b["count"] for b in leads} == {12}


def test_no_winner_is_named_until_there_are_enough_weeks():
    rng = np.random.default_rng(0)

    def run(days):
        forecasts, data = [], []
        for i in range(days):
            at = ISSUED + timedelta(days=i)
            valid = FIRST + timedelta(days=i)
            forecasts.append(issued(at, steps=1))
            data += [theirs(80, valid, at), actual(100 + rng.normal(0, 5), valid)]
        return summary(pairs(pl.concat(forecasts), frame(data), LATE))

    early = run(7 * WEEKS_NEEDED)
    assert early["gain"] is None
    assert "Too early" in report(early)
    late = run(7 * WEEKS_NEEDED + 1)
    middle, low, high = late["gain"]
    assert 0 < low < middle < high
    assert "Cut in error compared with NESO" in report(late)


def test_nothing_to_score():
    rows = pairs(pl.DataFrame(schema=FORECAST), pl.DataFrame(schema=SCHEMA), LATE)
    assert summary(rows) is None
    assert "No live forecast" in report(None)


def test_score_command_reads_saved_files(tmp_path, capsys, monkeypatch):
    assert load(tmp_path, LATE).is_empty()
    store.write(issued(), store.forecast_path(tmp_path, ISSUED), FORECAST)
    store.write(frame([theirs(130)]), store.live_path(tmp_path, "neso", ISSUED))
    seen = FIRST + HALF + HOUR
    store.write(frame([actual(115)]), store.live_path(tmp_path, "neso", seen))
    monkeypatch.setattr("sys.argv", ["gridcast", "--data", str(tmp_path), "score"])
    assert cli.main() == 0
    page = write(tmp_path, tmp_path / "site", LATE).read_text(encoding="utf-8")
    assert (tmp_path / "site" / "status.html").exists()
    assert embedded(page)["scores"]["all"]["ours"] == 15
    assert "| All | 15.0 | 15.0 | 0% | 100% | 1 |" in capsys.readouterr().out


def test_look_back_uses_the_last_forecast_made_early_enough():
    times = [ISSUED + i * HOUR for i in range(5)]
    forecasts = pl.concat([issued(at, value=100 + i) for i, at in enumerate(times)])
    valid = [FIRST + i * HALF for i in range(96)]
    data = [theirs(90, v, at) for at in times for v in valid] + [actual(110, v) for v in valid]
    result = {b["hours"]: b for b in look_back(pairs(forecasts, frame(data), LATE), FIRST)}
    points = {p["at"]: p for p in result[24]["points"]}
    # Issued 40 seconds past the hour, so the forecast from 24 hours before just misses.
    assert points[ISSUED.replace(second=0) + 26 * HOUR]["ours"] == 101
    assert points[ISSUED.replace(second=0) + 26 * HOUR + HALF]["ours"] == 102
    assert min(points) == FIRST + 24 * HOUR
    # The last forecast covers six more hours: later ones would be from over three hours before.
    assert max(points) == ISSUED.replace(second=0) + 31 * HOUR
    assert result[24]["neso"] == 20
    assert set(result) == {6, 24, 42}


def test_look_back_leaves_gaps_and_old_half_hours_out():
    valid = [FIRST + i * HALF for i in (48, 49, 52)]
    data = frame([*(theirs(90, v) for v in valid), *(actual(110, v) for v in valid)])
    rows = pairs(issued(), data, LATE)
    [result] = look_back(rows, FIRST)
    assert [p["actual"] for p in result["points"]] == [110, 110, None, None, 110]
    assert result["count"] == 3
    assert look_back(rows, FIRST + timedelta(days=9)) == []
