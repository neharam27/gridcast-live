from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast.combine import best_weights, join, points, report, spans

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


def test_locked_holdout_is_refused():
    late = tables(days=3, start=datetime(2026, 6, 29, tzinfo=UTC))
    with pytest.raises(ValueError, match="reserved"):
        join(*late)
