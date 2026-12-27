import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from gridcast import cli, final
from gridcast.backtest import HOLDOUT
from gridcast.combine import KEYS

HOUR = timedelta(hours=1)
FIRST = datetime(2025, 1, 1, tzinfo=UTC)
START, END = datetime(2025, 7, 1, tzinfo=UTC), datetime(2025, 9, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def world():
    """Eight months in which the two models' errors are independent, so mixing them helps."""
    rng = np.random.default_rng(4)
    days = (END - FIRST).days
    issued = [FIRST + 6 * HOUR * i for i in range(4 * days)]
    rows = pl.DataFrame({"origin": issued}).join(
        pl.DataFrame({"step": range(96)}, schema={"step": pl.Int16}), how="cross"
    )
    rows = rows.with_columns(valid_at=pl.col("origin") + pl.col("step") * timedelta(minutes=30))
    hour = pl.col("valid_at").dt.hour() + pl.col("valid_at").dt.minute() / 60
    rows = rows.with_columns(target=150 + 50 * (2 * np.pi * hour / 24).sin())
    table = rows.with_columns(target_known_at=pl.col("valid_at") + HOUR)

    def off(size: float) -> pl.Series:
        return rows["target"] + pl.Series(rng.normal(0, size, rows.height))

    ours = rows.select(
        *KEYS,
        pl.Series("same time", off(40)),
        pl.Series("linear", off(20)),
        pl.Series("lightgbm", off(15)),
        pl.Series("hybrid", off(10)),
    )
    point = off(10)
    ends = {"low_95": -20, "low_80": -13, "high_80": 13, "high_95": 20}
    theirs = rows.select("origin", "step").with_columns(
        point=point, **{name: point + size for name, size in ends.items()}
    )
    return table, ours, theirs


@pytest.fixture(scope="module")
def results(world):
    return final.evaluate(*world, START, END)


def test_only_the_asked_period_is_scored(results):
    for name, rows in results.items():
        assert rows["origin"].min() >= START, name
        assert rows["origin"].max() < END, name
    assert results["points"]["origin"].n_unique() == 4 * (END - START).days


def test_later_outcomes_do_not_change_earlier_forecasts(world, results):
    table, ours, theirs = world
    later = pl.col("valid_at") >= START + timedelta(days=31)
    changed = [
        t.with_columns(target=pl.when(later).then(999.0).otherwise("target")) for t in (table, ours)
    ]
    again = final.evaluate(*changed, theirs, START, END)
    july = pl.col("origin") < START + timedelta(days=29)
    for name, columns in (("points", ["combination"]), ("spans", ["low", "high"])):
        a, b = (r[name].filter(july).select(columns) for r in (results, again))
        assert a.height and a.equals(b)


def test_answers_follow_the_rules(results):
    rows = {row["question"]: row for row in final.answers(results)}
    assert list(rows) == list(final.QUESTIONS)
    main = rows["Does the combination beat the hybrid?"]
    # Averaging two independent errors of the same size cuts them by 1 - 1/sqrt(2).
    assert main["value"] == pytest.approx(29.3, abs=1)
    assert main["passed"]
    assert rows["Did the hybrid's 80% range hold 75% to 85% of the time?"]["passed"]
    # Two averaged errors rarely leave a range made for one.
    assert not rows["Did the combination's 80% range hold 75% to 85% of the time?"]["passed"]


def test_report_shows_both_periods(world, results):
    before = final.evaluate(*world, FIRST, START)
    text = final.report(results, before)
    assert text.count("| **Does the combination beat the hybrid?** |") == 1
    assert "until 2025-06-30" in text
    assert "| 2025-07 |" in text and "| 2025-08 |" in text and "| 2025-06 |" not in text


def test_the_last_forecast_ends_within_the_readings():
    assert final.END > HOLDOUT
    assert final.END + 48 * HOUR <= datetime(2026, 12, 22, tzinfo=UTC)


def test_finished_forecasts_are_never_made_again(tmp_path):
    made = []

    def make():
        made.append(1)
        return pl.DataFrame({"a": [len(made)]})

    for _ in range(2):
        assert final._once(tmp_path / "new" / "x.parquet", make)["a"].to_list() == [1]


def test_it_can_only_be_run_once(tmp_path, monkeypatch):
    out = tmp_path / "final.md"
    monkeypatch.setattr(final, "run", lambda *args: "done\n")
    monkeypatch.setattr(sys, "argv", ["gridcast", "final", "--out", str(out)])
    assert cli.main() == 0
    with pytest.raises(SystemExit):
        cli.main()
    assert out.read_text(encoding="utf-8") == "done\n"
