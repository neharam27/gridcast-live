from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import ablation
from gridcast.backtest import KEYS
from gridcast.features import build, origins
from gridcast.models import hybrid, inputs
from gridcast.schema import SCHEMA

START = datetime(2025, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def table():
    """Carbon that depends on the wind forecast alone, plus noise."""
    rows = build(pl.DataFrame(schema=SCHEMA), origins(START, START.replace(month=3)), steps=24)
    rng = np.random.default_rng(1)
    wind = rng.uniform(0, 20_000, rows.height)
    return rows.with_columns(
        wind_forecast=wind,
        demand_forecast=rng.uniform(20_000, 40_000, rows.height),
        target=250 - 0.01 * wind + rng.normal(0, 3, rows.height),
        target_known_at=pl.col("valid_at") + timedelta(hours=1),
    )


def test_every_input_but_the_step_is_in_a_group(table):
    prefixes = tuple(p for group in ablation.GROUPS.values() for p in group)
    assert [name for name in inputs(table) if not name.startswith(prefixes)] == ["step"]
    with pytest.raises(ValueError, match="No input"):
        ablation.blank(table, ("nonsense",))


def test_removed_inputs_are_hidden_in_training_and_forecasting(table):
    def spy(train, test):
        for part in (train, test):
            assert part["wind_forecast"].null_count() == part.height
            assert part["demand_forecast"].null_count() == 0
        assert train["target"].null_count() == 0
        return np.zeros(test.height)

    ablation.without(("wind_forecast",), spy)(table, table)


def test_only_the_input_that_matters_is_missed(table):
    train, test = table.head(4000), table.tail(1500)

    def error(model):
        return np.abs(model(train, test) - test["target"].to_numpy()).mean()

    def small(a, b):
        return hybrid(a, b, 60)

    full = error(small)
    assert full < 6
    assert error(ablation.without(("wind_forecast",), small)) > 5 * full
    assert error(ablation.without(("demand_forecast",), small)) == pytest.approx(full, rel=0.1)
    # The clock can be removed too, although the linear part turns it into waves.
    assert error(ablation.without(ablation.GROUPS["calendar and clock"], small)) < 2 * full


def saved(folder: Path, early: dict, late: dict) -> pl.DataFrame:
    """Forecasts that are wrong by 10 in full, and by the given amounts without each group."""
    times = [datetime(2025, 9, 1, tzinfo=UTC) + timedelta(hours=6 * i) for i in range(900)]
    full = pl.DataFrame({"origin": times}).with_columns(
        step=pl.lit(0, pl.Int16), valid_at=pl.col("origin"), target=100.0, hybrid=110.0
    )
    more = [full.with_columns(step=pl.lit(step, pl.Int16)).select(full.columns) for step in (0, 90)]
    full = pl.concat(more)
    first = pl.col("origin") < datetime(2026, 1, 1, tzinfo=UTC)
    for name in ablation.GROUPS:
        wrong = pl.when(first).then(early.get(name, 12.0)).otherwise(late.get(name, 12.0))
        full.select(*KEYS, (100 + wrong).alias(name)).write_parquet(folder / f"{name}.parquet")
    return ablation.load(folder, full)


def test_report_ranks_groups_and_keeps_the_full_model(tmp_path):
    rows = saved(tmp_path, {"sunshine": 20.0}, {"sunshine": 20.0})
    assert ablation.rise(rows, "sunshine") == pytest.approx((100, 100, 100))
    text = ablation.report(rows)
    lines = text.splitlines()
    assert lines[4].startswith("| nothing (the full model) | 10.00 | - |")
    assert lines[5].startswith("| sunshine | 20.00 | +100.0% (+100.0 to +100.0) |")
    assert "so nothing is dropped" in text


def test_a_group_is_dropped_only_if_that_holds_in_2026(tmp_path):
    assert ablation.decide(saved(tmp_path, {"sunshine": 9.0}, {"sunshine": 9.0})) == (
        "sunshine",
        True,
    )
    rows = saved(tmp_path, {"sunshine": 9.0}, {"sunshine": 11.0, "temperature": 1.0})
    assert ablation.decide(rows) == ("sunshine", False)
    assert "does not replace" in ablation.report(rows)


def test_finished_groups_are_not_run_again(tmp_path, monkeypatch, table):
    seen = []

    def fake(table, models):
        seen.extend(models)
        return pl.DataFrame({"origin": [START]})

    monkeypatch.setattr(ablation, "run", fake)
    ablation.backtest(table, tmp_path)
    (tmp_path / "temperature.parquet").unlink()
    ablation.backtest(table, tmp_path)
    assert seen == [*ablation.GROUPS, "temperature"]
