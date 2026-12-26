from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import adaptive, ranges
from gridcast.adaptive import BLOCKS, ENDS, PROMISED, Levels
from gridcast.backtest import HOLDOUT
from gridcast.features import build, origins
from gridcast.schema import SCHEMA

START = datetime(2025, 1, 1, tzinfo=UTC)
CHANGE = datetime(2025, 5, 1, tzinfo=UTC)
END = datetime(2025, 7, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)
SOME = {"fixed speed": ("aci", 0.0), "aci": ("aci", 0.1), "laci": ("laci", 0.1)}


@pytest.fixture(scope="module")
def world():
    """Forecasts of 200 that start to run 15 too low in May."""
    table = build(pl.DataFrame(schema=SCHEMA), origins(START, END), steps=96)
    noise = np.random.default_rng(3).normal(0, 10, table.height)
    table = table.with_columns(
        target=pl.Series(200 + noise) + pl.when(pl.col("origin") >= CHANGE).then(15).otherwise(0),
        target_known_at=pl.col("valid_at") + HOUR,
    )
    return table, table.select("origin", "step", point=pl.lit(200.0))


@pytest.fixture(scope="module")
def result(world):
    return adaptive.run(*world, SOME)


def test_without_adjusting_it_is_the_fixed_method(world, result):
    usual = ranges.run(*world, {"fixed": ranges.fixed}).sort("level", "origin", "step")
    for name in ("fixed", "fixed speed"):
        ours = result.filter(method=name).sort("level", "origin", "step")
        assert ours.height == usual.height
        for end in ("low", "high"):
            np.testing.assert_allclose(ours[end], usual[end], atol=1e-6)


def test_ranges_recover_after_forecasts_start_to_run_low(result):
    settled = result.filter(pl.col("origin").dt.month() == 6, pl.col("level") == 0.8)
    held = dict(ranges.score(settled).select("method", "coverage").iter_rows())
    assert held["fixed"] < 0.65
    assert held["aci"] == pytest.approx(0.8, abs=0.04)
    assert held["laci"] > 0.76
    # The end that is missed moves out, and the other one moves in.
    ends = settled.group_by("method").agg(pl.col("low", "high").mean())
    low, high = (dict(ends.select("method", end).iter_rows()) for end in ("low", "high"))
    assert high["aci"] > high["fixed"] + 5
    assert low["aci"] > low["fixed"] + 5


def test_changing_the_future_does_not_change_a_range(world):
    table, points = world
    until = CHANGE + timedelta(days=3)
    points = points.filter(pl.col("origin") <= until)
    unknown = pl.col("target_known_at") > until
    altered = table.with_columns(target=pl.when(unknown).then(5000.0).otherwise("target"))
    before, after = (adaptive.run(t, points, SOME).drop("target") for t in (table, altered))
    assert before["origin"].max() == until
    assert before.equals(after)
    # An outcome known just in time does count, so the check above is not empty.
    known = pl.col("target_known_at") > until - timedelta(days=1)
    altered = table.with_columns(target=pl.when(known).then(5000.0).otherwise("target"))
    assert not before.equals(adaptive.run(altered, points, SOME).drop("target"))


def test_ranges_are_nested_and_hold_the_forecast():
    table = np.sort(np.random.default_rng(0).normal(5, 10, (BLOCKS, len(adaptive.GRID))), axis=1)
    for aim in ([0.5] * 4, [0.4, 0.001, 0.5, 0.5], [0.1, 0.1, 0.3, 0.4]):
        found = adaptive.offsets(table, np.tile(aim, (BLOCKS, 1)))
        low_80, high_80, low_95, high_95 = found.T
        assert (low_95 <= low_80).all() and (low_80 <= 0).all()
        assert (high_95 >= high_80).all() and (high_80 >= 0).all()


def test_error_table_matches_numpy():
    rng = np.random.default_rng(2)
    steps, errors = rng.integers(0, 96, 5000), rng.normal(0, 10, 5000)
    found = adaptive.error_table(steps, errors)
    for block in range(BLOCKS):
        expected = np.quantile(errors[steps // 12 == block], adaptive.GRID)
        np.testing.assert_allclose(found[block], expected, atol=1e-9)


def test_aci_update_by_hand():
    levels = Levels("aci", 0.1)
    missed = np.full((BLOCKS, len(ENDS)), 0.5)
    days = np.zeros(BLOCKS)
    days[0] = 0.25
    levels.update(missed, days)
    # 0.1 a day, for a quarter of a day, times the gap between 10% and 50%.
    assert levels.aim[0, 0] == pytest.approx(0.1 + 0.1 * 0.25 * (0.1 - 0.5))
    np.testing.assert_allclose(levels.aim[1:], np.tile(PROMISED, (BLOCKS - 1, 1)))


def test_aci_does_not_depend_on_how_often_it_is_updated():
    together, apart = Levels("aci", 0.1), Levels("aci", 0.1)
    missed = np.full((BLOCKS, len(ENDS)), 0.2)
    together.update(missed, np.full(BLOCKS, 0.25))
    for _ in range(6):
        apart.update(missed, np.full(BLOCKS, 0.25 / 6))
    np.testing.assert_allclose(together.aim, apart.aim)


def test_laci_by_hand_gives_more_weight_to_misses_in_a_cluster():
    levels, days = Levels("laci", 0.1), np.full(BLOCKS, 1.0)
    first, second = (np.full((BLOCKS, len(ENDS)), share) for share in (0.6, 0.3))
    levels.update(first, days)
    aim = levels.aim.copy()
    levels.update(second, days)
    weights = np.array([24 * 0.95**24 * 0.5, 24 * 0.2])  # how far each day was over 10%
    average = (weights * [0.6, 0.3]).sum() / (weights.sum() + 1e-4)
    assert levels.aim[0, 0] == pytest.approx(max(aim[0, 0] + 0.1 * (0.1 - average), 0.001))
    # With nothing missed, the ranges slowly narrow again.
    calm = Levels("laci", 0.1)
    calm.update(np.zeros((BLOCKS, len(ENDS))), days)
    assert calm.aim[0, 0] == pytest.approx(0.11)


def test_holdout_is_locked(world):
    late = pl.DataFrame({"origin": [HOLDOUT], "step": [0], "point": [1.0]})
    with pytest.raises(ValueError, match="reserved"):
        adaptive.run(world[0], late)


def test_choice_uses_2025_only_and_must_hold_in_2026(monkeypatch):
    monkeypatch.setattr(adaptive, "RULES", {"a": None, "b": None})
    issued = pl.datetime_range(
        datetime(2025, 7, 1, tzinfo=UTC), datetime(2026, 6, 29, tzinfo=UTC), "6h", eager=True
    )
    rng = np.random.default_rng(1)
    keys = pl.DataFrame({"origin": issued, "step": 0, "valid_at": issued})
    keys = keys.with_columns(target=pl.Series(rng.normal(100, 10, len(issued))))
    later = pl.col("origin") >= adaptive.CONFIRM

    def rows(name, level, early, late):
        half = pl.when(later).then(late).otherwise(early)
        labels = pl.lit(name).alias("method"), pl.lit(level).alias("level")
        return keys.with_columns(*labels, low=100.0 - half, high=100.0 + half)

    def world(late):
        right = {0.8: 12.8, 0.95: 19.6}
        return pl.concat(
            part
            for level, size in right.items()
            for part in (
                rows("fixed", level, size / 2, size / 2),
                rows("a", level, size, late * size),
                rows("b", level, size * 2, size),
            )
        )

    chosen, replace, gap, _ = adaptive.decide(world(1.0))
    assert (chosen, replace) == ("a", True) and gap[1] > 0
    assert adaptive.decide(world(0.4))[:2] == ("a", False)
    text = adaptive.report(world(1.0))
    assert "## 95% ranges" in text and "so it replaces them." in text
