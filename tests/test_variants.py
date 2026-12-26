from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import models
from gridcast.variants import add_reference, decide, report


def rows(early, late):
    """Hybrid errors of -10 and, for each candidate, the given error in 2025 and 2026."""
    origins = [datetime(2025, 9, 1, tzinfo=UTC) + timedelta(hours=6 * i) for i in range(900)]
    base = pl.DataFrame({"origin": origins}).with_columns(
        step=pl.lit(0, pl.Int16), valid_at=pl.col("origin"), target=45.0, hybrid=35.0
    )
    first = pl.col("origin") < datetime(2026, 1, 1, tzinfo=UTC)
    return base.with_columns(
        **{n: 45.0 - pl.when(first).then(early[n]).otherwise(late[n]) for n in early}
    )


def test_choice_uses_2025_only_and_must_hold_in_2026():
    better = rows({"a": 6.0, "b": 8.0}, {"a": 7.0, "b": 1.0})
    assert decide(better)[:2] == ("a", True)  # b would have won on 2026
    worse = rows({"a": 6.0, "b": 8.0}, {"a": 12.0, "b": 1.0})
    assert decide(worse)[:2] == ("a", False)
    assert "does not replace" in report(worse)


def test_log_line_cannot_go_below_zero_or_explode():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 600)

    def table(x):
        return pl.DataFrame({"x": x}).with_columns(
            step=pl.lit(0, pl.Int16), local_hour=0, weekday=1, month=1
        )

    train = table(x).with_columns(target=pl.Series(np.exp(4 + 0.5 * x)))
    fitted = models.fit_linear(train, log=True).predict(table([-20.0, 0.0, 20.0]))
    assert 0 < fitted[0] < 1
    assert fitted[1] == pytest.approx(np.exp(4), rel=0.05)
    assert fitted[2] == pytest.approx(models.HIGHEST)


def test_trees_can_see_the_line():
    rng = np.random.default_rng(1)
    x = pl.DataFrame({"x": rng.normal(0, 1, 5000)}).with_columns(
        step=pl.lit(0, pl.Int16), local_hour=0, weekday=1, month=1
    )
    train = x.with_columns(target=(50 + 20 * pl.col("x")).clip(40))
    plain, seen = (models.fit_hybrid(train, 30, show_line=show) for show in (False, True))
    assert "line" not in plain.trees.feature_name()
    assert "line" in seen.trees.feature_name()
    assert "line" not in seen.inputs
    # A pure function of the inputs either way, and the same as adding the parts by hand.
    line = seen.linear.predict(x)
    parts = line + seen.trees.predict(
        models._matrix(x.with_columns(line=pl.Series(line)), seen.trees.feature_name())
    )
    np.testing.assert_allclose(seen.predict(x), parts)


def test_floor_only_raises_forecasts_below_it():
    keys = pl.DataFrame({"origin": [1, 2, 3], "step": [0, 0, 0]})
    result = add_reference(
        keys.with_columns(floor=30.0), keys.with_columns(hybrid=pl.Series([5.0, 30.0, 90.0]))
    )
    assert result["floor"].to_list() == [30, 30, 90]
    assert result["hybrid"].to_list() == [5, 30, 90]
