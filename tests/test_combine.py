from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from test_scoreboard import FIRST, HOUR, ISSUED, issued

from gridcast import store
from gridcast.backtest import HOLDOUT
from gridcast.combine import best_weights, blend, issue, join, points, report, save_weights, spans
from gridcast.live import FORECAST

START = datetime(2025, 2, 1, tzinfo=UTC)
HALF = timedelta(minutes=30)


def tables(days=120, ours=6.0, theirs=6.0, seed=0, start=START):
    """Two unbiased models with independent errors of the given sizes."""
    rng = np.random.default_rng(seed)
    keys = pl.DataFrame(
        [(start + timedelta(days=d), s) for d in range(days) for s in range(96)],
        schema={"origin": pl.Datetime("us", "UTC"), "step": pl.Int16},
        orient="row",
    ).with_columns(valid_at=pl.col("origin") + pl.col("step") * HALF)
    target = 100 + rng.normal(0, 20, keys.height)
    a, b = (target + rng.normal(0, size, keys.height) for size in (ours, theirs))
    own = keys.with_columns(target=pl.Series(target), hybrid=pl.Series(a))
    rival = keys.select("origin", "step").with_columns(
        point=pl.Series(b),
        **{f"low_{n}": pl.Series(b - w) for n, w in ((80, 8), (95, 12))},
        **{f"high_{n}": pl.Series(b + w) for n, w in ((80, 8), (95, 12))},
    )
    fixed = pl.concat(
        keys.select("origin", "step").with_columns(
            method=pl.lit("fixed"), level=level, low=pl.Series(a - w), high=pl.Series(a + w)
        )
        for level, w in ((0.8, 8.0), (0.95, 12.0))
    )
    return own, rival, fixed


def test_average_and_weights():
    result = points(join(*tables(ours=3, theirs=12)))
    middle = (result["hybrid"] + result["chronos"]) / 2
    assert result["average"].equals(middle, check_names=False)
    first = result.filter(pl.col("origin") < datetime(2025, 3, 1, tzinfo=UTC))
    assert (first["weighted"] - first["average"]).abs().max() < 1e-9  # nothing learned yet
    weights = best_weights(join(*tables(ours=3, theirs=12)))
    assert all(0.8 < w <= 1 for w in weights.values())
    assert set(weights) == set(range(0, 48, 6))


def test_weights_and_ranges_never_use_later_outcomes():
    own, rival, fixed = tables()
    cut = datetime(2025, 5, 1, tzinfo=UTC)
    changed = own.with_columns(
        target=pl.when(pl.col("valid_at") + timedelta(hours=1) > cut)
        .then(pl.col("target") + 500)
        .otherwise("target")
    )
    month = pl.col("origin").is_between(cut, datetime(2025, 5, 31, tzinfo=UTC), closed="left")
    a, b = (points(join(table, rival, fixed)) for table in (own, changed))
    assert a.filter(month)["weighted"].equals(b.filter(month)["weighted"])
    a, b = (spans(table, "average").filter(month).select("low", "high") for table in (a, b))
    assert a.equals(b)
    assert a.height > 0


def test_ranges_hold_about_as_often_as_promised():
    result = spans(points(join(*tables())), "average")
    held = result.filter(pl.col("method") == "combination, past errors").with_columns(
        held=pl.col("target").is_between("low", "high")
    )
    shares = dict(held.group_by("level").agg(pl.col("held").mean()).iter_rows())
    assert shares[0.8] == pytest.approx(0.8, abs=0.03)
    assert shares[0.95] == pytest.approx(0.95, abs=0.02)


def test_decisions_follow_the_rules():
    equal = report(join(*tables()))
    assert "so the average is used" in equal
    assert "The combination is used." in equal
    # A much worse partner: plain averaging would hurt, so weights are learned.
    assert "so the weighted is used" in report(join(*tables(ours=3, theirs=40)))


def test_stored_weights_ignore_readings_in_the_locked_period(tmp_path):
    own, rival, fixed = tables(days=60, start=datetime(2026, 5, 2, tzinfo=UTC))
    assert own["valid_at"].max() > HOLDOUT
    changed = own.with_columns(
        target=pl.when(pl.col("valid_at") >= HOLDOUT).then(pl.lit(9999.0)).otherwise("target")
    )
    a, b = (save_weights(join(t, rival, fixed), tmp_path / "w.json") for t in (own, changed))
    assert a == b


def test_locked_holdout_is_refused():
    late = tables(days=3, start=datetime(2026, 6, 29, tzinfo=UTC))
    with pytest.raises(ValueError, match="reserved"):
        join(*late)


WEIGHTS = {"name": "combination-x", "hybrid_share": {str(b): b / 100 for b in range(0, 48, 6)}}


def test_live_blend_uses_the_weight_for_each_lead():
    result = blend(issued(value=100.0), issued(value=200.0), WEIGHTS)
    assert result.schema == pl.Schema(FORECAST)
    assert result["valid_at"][0] == FIRST
    assert result["forecast"].to_list()[:12] == [200.0] * 12  # share 0 for the first six hours
    assert result["forecast"][12] == pytest.approx(194)
    assert result["forecast"][-1] == pytest.approx(158)
    assert (result["low_80"][0], result["high_80"][0]) == (140, 160)  # ends are averaged


def test_live_blend_needs_the_same_snapshot():
    with pytest.raises(ValueError, match="same snapshot"):
        blend(issued(), issued(ISSUED + HOUR), WEIGHTS)


def test_combination_is_issued_once_and_only_for_the_future(tmp_path):
    weights = tmp_path / "weights.json"
    content = save_weights(join(*tables(ours=3, theirs=12)), weights)
    assert set(content["hybrid_share"]) == {str(b) for b in range(0, 48, 6)}
    partner = store.forecast_path(tmp_path, ISSUED, "chronos-3-small")
    store.write(issued(value=200.0), partner, FORECAST)
    with pytest.raises(FileNotFoundError, match="same snapshot"):
        issue(tmp_path, partner, weights, ISSUED)
    store.write(issued(value=100.0), store.forecast_path(tmp_path, ISSUED), FORECAST)
    path = issue(tmp_path, partner, weights, FIRST)
    assert path.parts[-3] == "combination"
    assert pl.read_parquet(path)["valid_at"].min() == FIRST + HALF
    with pytest.raises(FileExistsError):
        issue(tmp_path, partner, weights, FIRST)
