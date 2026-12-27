import json
import re
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from test_quality import HALF, NOW, row, snapshot

from gridcast import cli, store
from gridcast.report import cleanest, coverage, render, summarise
from gridcast.schema import SCHEMA

HOUR = timedelta(hours=1)


def embedded(page):
    return json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))


def test_coverage_marks_missed_hours_and_leaves_the_current_one_open():
    now = NOW + 20 * timedelta(minutes=1)
    saved = [NOW - 3 * HOUR + timedelta(minutes=47), NOW - HOUR]
    hours = coverage(saved, now, saved[0])
    assert [(h["hour"], h["saved"]) for h in hours] == [
        (NOW - 3 * HOUR, True),
        (NOW - 2 * HOUR, False),
        (NOW - HOUR, True),
    ]
    assert coverage([*saved, now], now, saved[0])[-1] == {"hour": NOW, "saved": True}


def test_coverage_is_limited_to_a_week_but_counts_gaps_at_its_start():
    hours = coverage([NOW], NOW, NOW - timedelta(days=30))
    assert len(hours) == 7 * 24
    assert sum(h["saved"] for h in hours) == 1


def test_healthy_summary():
    summary = summarise(snapshot(), NOW)
    assert summary["issues"] == []
    assert all(feed["ok"] for feed in summary["feeds"])
    assert len(summary["forecast"]) == 96
    assert summary["last_snapshot"] == NOW


def test_late_and_absent_feeds_are_not_fresh():
    data = snapshot(carbon_actual=(75, NOW - 9 * HOUR, NOW), wind_forecast=None)
    feeds = {f["name"]: f for f in summarise(data, NOW)["feeds"]}
    assert not feeds["NESO measured carbon"]["ok"]
    assert feeds["NESO measured carbon"]["age"] == 9
    assert not feeds["Elexon wind forecast"]["ok"]
    assert feeds["Elexon wind forecast"]["newest"] is None


def test_missing_and_bad_measurements_are_shown_as_gaps():
    readings = [(50, 4), (0, 3), (60, 1)]  # 0 is impossible, and nothing covers slot 2
    rows = [row("carbon_actual", v, NOW - i * HALF, NOW) for v, i in readings]
    data = pl.concat([snapshot(carbon_actual=None), pl.DataFrame(rows, schema=SCHEMA)])
    assert [p["value"] for p in summarise(data, NOW)["actual"]][-4:] == [50, None, None, 60]


def test_only_the_newest_forecast_is_drawn():
    data = pl.concat([snapshot(NOW - 5 * HOUR), snapshot()])
    summary = summarise(data, NOW)
    assert summary["forecast"][0]["at"] == NOW + HALF
    assert max(gap["hours"] for gap in summary["gaps"]) == 5


@pytest.mark.parametrize("name", ["dashboard", "status"])
def test_page_still_renders_with_no_data(name):
    html = render(summarise(pl.DataFrame(schema=SCHEMA), NOW), name)
    assert "__" not in html
    page = embedded(html)
    assert page["last_snapshot"] is None
    assert page["issues"][0]["fatal"]


def test_values_cannot_break_out_of_the_page():
    summary = summarise(snapshot(), NOW)
    summary["issues"] = [{"fatal": False, "message": "</script><b>"}]
    page = render(summary)
    assert "</script><b>" not in page
    assert embedded(page)["issues"][0]["message"] == "</script><b>"


@pytest.mark.parametrize("days_ago", [0, 20])
def test_report_command_writes_the_page(tmp_path, monkeypatch, days_ago):
    now = datetime.now(UTC).replace(microsecond=0)
    first = now - timedelta(days=days_ago)
    for moment in {first, now}:
        store.write(snapshot(moment), store.live_path(tmp_path, "neso", moment))
    assert store.first_snapshot(tmp_path) == first
    out = tmp_path / "site"
    argv = ["gridcast", "--data", str(tmp_path), "report", "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    assert cli.main() == 0
    page = embedded((out / "status.html").read_text(encoding="utf-8"))
    assert page["started"] == first.isoformat()
    assert page["hours"][-1]["saved"]


def forecast(values, start=NOW):
    times = [start + i * HALF for i in range(len(values))]
    return pl.DataFrame({"valid_at": times, "forecast": [float(v) for v in values]})


def test_cleanest_hours_are_a_full_window_in_the_next_day():
    values = [100] * 96
    values[10:16] = [40] * 6
    values[30:36] = [200] * 6
    values[60:66] = [0] * 6  # cleaner still, but more than a day away
    result = cleanest(forecast(values), NOW)
    low, high = result["lowest"], result["highest"]
    assert (low["start"], low["end"], low["value"]) == (NOW + 5 * HOUR, NOW + 8 * HOUR, 40)
    assert (high["start"], high["value"]) == (NOW + 15 * HOUR, 200)
    assert result["average"] == (36 * 100 + 6 * 40 + 6 * 200) / 48


def test_cleanest_hours_never_start_in_the_past_or_span_a_gap():
    values = [10] * 6 + [50] * 12
    assert cleanest(forecast(values), NOW + 3 * HOUR)["lowest"]["value"] == 50
    broken = forecast([10] * 8).filter(pl.col("valid_at") != NOW + 4 * HALF)
    assert cleanest(broken, NOW) is None
