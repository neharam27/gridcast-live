from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import ranges
from gridcast.backtest import HOLDOUT
from gridcast.features import build, origins
from gridcast.schema import SCHEMA

START = datetime(2025, 1, 1, tzinfo=UTC)
APRIL = datetime(2025, 4, 1, tzinfo=UTC)
END = datetime(2025, 6, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)


@pytest.fixture(scope="module")
def world():
    """Point forecasts of 100 whose errors are four times larger when wind is high."""
    table = build(pl.DataFrame(schema=SCHEMA), origins(START, END), steps=24)
    rng = np.random.default_rng(3)
    wind = rng.uniform(0, 20_000, table.height)
    noise = rng.normal(0, np.where(wind > 10_000, 20, 5))
    table = table.with_columns(
        wind_forecast=wind, target=100 + noise, target_known_at=pl.col("valid_at") + HOUR
    )
    return table, table.select("origin", "step", point=pl.lit(100.0))


@pytest.fixture(scope="module")
def result(world):
    return ranges.run(*world)


def test_every_method_holds_about_as_often_as_promised(result):
    for row in ranges.score(result).iter_rows(named=True):
        assert row["coverage"] == pytest.approx(row["level"], abs=0.03), row


def test_adaptive_ranges_widen_only_when_errors_are_large(world, result):
    windy = world[0].select("origin", "step", windy=pl.col("wind_forecast") > 10_000)
    rows = ranges.with_scores(result.join(windy, on=["origin", "step"])).filter(level=0.8)
    found = {
        (name, windy): (width, held)
        for name, windy, width, held in rows.group_by("method", "windy")
        .agg(pl.col("width").mean(), pl.col("held").mean())
        .iter_rows()
    }
    assert found["fixed", True][0] == pytest.approx(found["fixed", False][0], rel=0.02)
    assert found["fixed", True][1] < 0.7 < 0.95 < found["fixed", False][1]
    for name in ("scaled", "quantile"):
        assert found[name, True][0] > 3 * found[name, False][0]
        for windy in (True, False):
            assert found[name, windy][1] == pytest.approx(0.8, abs=0.05)


def test_changing_the_future_does_not_change_a_range(world):
    table, points = world
    until_may = points.filter(pl.col("origin") < datetime(2025, 5, 1, tzinfo=UTC))
    unknown = pl.col("target_known_at") > APRIL
    altered = table.with_columns(target=pl.when(unknown).then(5000.0).otherwise("target"))
    before, after = (ranges.run(t, until_may).drop("target") for t in (table, altered))
    assert before.height > 0
    assert before.equals(after)


def test_methods_never_see_the_outcome(world):
    seen = []

    def spy(past, test):
        seen.append((past["target_known_at"].max(), test["origin"].min(), set(test.columns)))
        for _ in ranges.LEVELS:
            yield np.zeros(test.height), np.zeros(test.height)

    ranges.run(*world, {"spy": spy})
    assert len(seen) == 2
    for newest, first, columns in seen:
        assert newest <= first
        assert not columns & {"target", "target_known_at", "error", "point"}


def test_interval_score_by_hand():
    rows = pl.DataFrame({"level": [0.8] * 3, "low": [90.0] * 3, "high": [110.0] * 3})
    rows = rows.with_columns(target=pl.Series([100.0, 85.0, 112.0]))
    found = ranges.with_scores(rows)
    assert found["held"].to_list() == [True, False, False]
    # Each unit outside an 80% range costs 2 / 0.2 = 10.
    assert found["score"].to_list() == pytest.approx([20, 70, 40])


def test_ranges_never_go_below_zero(world):
    table, points = world
    result = ranges.run(table, points.with_columns(point=pl.lit(3.0)), {"fixed": ranges.fixed})
    assert result["low"].min() >= 0


def test_holdout_is_locked(world):
    late = pl.DataFrame({"origin": [HOLDOUT], "step": [0], "point": [1.0]})
    with pytest.raises(ValueError, match="reserved"):
        ranges.run(world[0], late)


def test_report_covers_both_levels(result):
    text = ranges.report(result)
    assert "## 80% ranges" in text and "## 95% ranges" in text and "| 6-12 |" in text
