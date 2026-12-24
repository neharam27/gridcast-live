from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import backtest, models
from gridcast.features import build, origins
from gridcast.schema import SCHEMA

START = datetime(2025, 1, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)


@pytest.fixture(scope="module")
def table():
    """Four months in which carbon depends on wind and the time of day, plus noise."""
    issue_times = origins(START, datetime(2025, 5, 1, tzinfo=UTC))
    rows = build(pl.DataFrame(schema=SCHEMA), issue_times, steps=48)
    rng = np.random.default_rng(1)
    wind = rng.uniform(0, 20_000, rows.height)
    hour = rows["local_hour"].to_numpy()
    target = 250 - 0.01 * wind + 20 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 3, len(wind))
    return rows.with_columns(
        wind_forecast=wind,
        carbon_last=pl.lit(150.0),
        carbon_same_time=pl.lit(160.0),
        target=target,
        target_known_at=pl.col("valid_at") + HOUR,
    )


def test_models_only_see_outcomes_known_when_trained(table):
    seen = []

    def spy(train, test):
        seen.append((train["target_known_at"].max(), test["origin"].min(), test.columns))
        return np.zeros(test.height)

    result = backtest.run(
        table, {"spy": spy}, datetime(2025, 3, 1, tzinfo=UTC), START.replace(month=5)
    )
    assert len(seen) == 2  # retrained each month
    for newest_outcome, first_issue, columns in seen:
        assert newest_outcome <= first_issue
        assert "target" not in columns and "target_known_at" not in columns
    assert (
        result.height == table.filter(pl.col("origin") >= datetime(2025, 3, 1, tzinfo=UTC)).height
    )


def test_changing_the_future_does_not_change_a_forecast(table):
    chosen = {"linear": models.linear, "hybrid": lambda a, b: models.hybrid(a, b, 20)}
    start, end = datetime(2025, 3, 1, tzinfo=UTC), datetime(2025, 4, 1, tzinfo=UTC)
    altered = table.with_columns(
        target=pl.when(pl.col("target_known_at") > start).then(9999.0).otherwise("target")
    )
    before, after = (backtest.run(t, chosen, start, end).drop("target") for t in (table, altered))
    assert before.equals(after)


def test_holdout_is_locked(table):
    late = backtest.HOLDOUT + timedelta(days=1)
    with pytest.raises(ValueError, match="reserved"):
        backtest.run(table, {}, START, late)


def test_months_cover_the_period_without_overlap():
    end = datetime(2025, 3, 10, tzinfo=UTC)
    spans = backtest.months(START, end)
    assert spans[0][0] == START and spans[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert len(spans) == 3


def predictions(target, **forecasts):
    n = len(target)
    return pl.DataFrame(
        {
            "origin": [START + i * timedelta(days=1) for i in range(n)],
            "step": [i % 24 for i in range(n)],
            "valid_at": [START + i * timedelta(days=1) for i in range(n)],
            "target": [None if t is None else float(t) for t in target],
            **{k: [None if v is None else float(v) for v in vs] for k, vs in forecasts.items()},
        }
    )


def test_scores_by_hand_on_shared_rows_only():
    # The third row lacks a forecast from b, and the fourth has no outcome.
    data = predictions([100, 100, 100, None], a=[110, 80, 500, 1], b=[100, 104, None, 1])
    rows = {r["model"]: r for r in backtest.score(data).iter_rows(named=True)}
    assert rows["a"]["rows"] == rows["b"]["rows"] == 2
    assert (rows["a"]["mae"], rows["a"]["bias"]) == (15, -5)
    assert rows["a"]["rmse"] == pytest.approx(250**0.5)
    assert rows["b"]["mae"] == 2


def test_not_a_number_counts_as_a_missing_forecast():
    data = predictions([100, 100], a=[90, 90], b=[float("nan"), 95])
    assert backtest.score(data)["rows"].to_list() == [1, 1]


def test_improvement_interval():
    rng = np.random.default_rng(0)
    target = np.full(700, 100.0)
    good, bad = target + rng.normal(0, 5, 700), target + rng.normal(0, 10, 700)
    twin = target + rng.normal(0, 10, 700)
    data = predictions(target, good=good, bad=bad, twin=twin)
    middle, low, high = backtest.improvement(data, "good", "bad")
    assert low < middle < high and 40 < middle < 60
    _, low, high = backtest.improvement(data, "twin", "bad")
    assert low < 0 < high  # no real difference


def test_learned_models_beat_the_simple_ones(table):
    chosen = models.MODELS | {
        "lightgbm": lambda a, b: models.lightgbm(a, b, 60),
        "hybrid": lambda a, b: models.hybrid(a, b, 60),
    }
    result = backtest.run(table, chosen, datetime(2025, 4, 1, tzinfo=UTC), START.replace(month=5))
    mae = dict(backtest.score(result).select("model", "mae").iter_rows())
    assert mae["linear"] < 4  # the noise alone gives about 2.4
    assert mae["lightgbm"] < 10 < mae["last value"]
    assert mae["hybrid"] < 4
    text = backtest.report(result)
    assert "| 0-6 |" in text and "| 18-24 |" in text


def test_linear_copes_with_missing_inputs(table):
    holes = table.with_columns(
        wind_forecast=pl.when(pl.col("step") % 5 == 0).then(None).otherwise("wind_forecast")
    )
    assert np.isfinite(models.linear(holes, holes.drop("target"))).all()


def test_hybrid_follows_a_level_never_seen_in_training(table):
    past = table.with_columns(carbon_last=pl.col("target"))
    future = past.with_columns(pl.col("carbon_last", "target") + 200)
    truth = future["target"].to_numpy()
    tree, hybrid = (
        np.abs(model(past, future.drop("target"), 30) - truth).mean()
        for model in (models.lightgbm, models.hybrid)
    )
    # Other inputs share some of the credit, so the linear part follows most of the jump, not all.
    assert hybrid < 40 < 100 < tree
