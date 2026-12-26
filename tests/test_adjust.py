import json
from datetime import timedelta

import numpy as np
import polars as pl
import pytest

pytest.importorskip("lightgbm")

from test_report import embedded
from test_scoreboard import FIRST, HALF, HOUR, ISSUED, actual, issued, theirs

from gridcast import adjust, scoreboard, store
from gridcast.adaptive import BLOCKS, ENDS, GRID, PROMISED, offsets
from gridcast.live import FORECAST
from gridcast.report import write
from gridcast.schema import frame

SETUP = {"name": "test", "kind": "aci", "rate": 0.05}
SETUP["errors"] = [((GRID - 0.5) * 100).tolist()] * BLOCKS  # 80% ranges reach 40 either way


def aim(readings, now, forecasts=None):
    return adjust.learn(forecasts or issued(), frame(readings), SETUP, now).aim


def test_levels_move_after_a_miss_and_only_for_that_block():
    now = ISSUED + 2 * HOUR
    found = aim([actual(115, after=timedelta(0))], now)
    # One half-hour, over the 80% range (110) but inside the 95% one (120).
    step = 0.05 / 48
    assert found[0] == pytest.approx(PROMISED + step * (PROMISED - [0, 1, 0, 0]))
    np.testing.assert_allclose(found[1:], np.tile(PROMISED, (BLOCKS - 1, 1)))


def test_readings_not_yet_seen_are_ignored():
    now = ISSUED + 2 * HOUR
    late = actual(500, after=2 * HOUR)
    assert late["collected_at"] > now
    np.testing.assert_allclose(aim([late], now), np.tile(PROMISED, (BLOCKS, 1)))
    # The first reading counts, not a later correction, so a repeat gives the same answer.
    both = [actual(100, after=timedelta(0)), actual(500, after=timedelta(minutes=10))]
    np.testing.assert_allclose(aim(both, now), aim(both[:1], now))


def test_issue_saves_adjusted_ranges_once_with_the_same_forecast(tmp_path):
    root, setup = tmp_path / "data", tmp_path / "ranges.json"
    setup.write_text(json.dumps(SETUP))
    path = store.write(issued(), store.forecast_path(root, ISSUED), FORECAST)
    now = ISSUED + timedelta(minutes=1)
    out = adjust.issue(root, setup, now)
    main, trial = pl.read_parquet(path), pl.read_parquet(out)
    assert out == store.forecast_path(root, ISSUED, "adaptive-ranges")
    assert trial.select("issued_at", "valid_at", "forecast").equals(
        main.select("issued_at", "valid_at", "forecast")
    )
    assert trial.row(0, named=True)["low_80"] == pytest.approx(60)
    assert trial["model"].unique().to_list() == ["m with test"]
    with pytest.raises(FileExistsError):
        adjust.issue(root, setup, now)

    # An hour later every reading was far too high, so there is more room above and less below.
    later = ISSUED + 4 * HOUR
    readings = [actual(400, FIRST + i * HALF, timedelta(0)) for i in range(6)]
    store.write(frame(readings), store.live_path(root, "neso", later))
    store.write(issued(later), store.forecast_path(root, later), FORECAST)
    with pytest.raises(ValueError, match="No main forecast"):
        adjust.issue(root, setup, later + HOUR)
    second = pl.read_parquet(adjust.issue(root, setup, later)).row(0, named=True)
    assert second["high_80"] > 140 and second["low_80"] > 60
    assert second["low_95"] <= second["low_80"] and second["high_95"] >= second["high_80"]


def test_live_and_backtest_learn_the_same(tmp_path):
    """Replaying issued forecasts gives the levels that a run in one go would."""
    rng = np.random.default_rng(5)
    readings, made = [], []
    levels = adjust.Levels("aci", 0.05)
    waiting = []
    values = 100 + rng.normal(0, 30, 200)
    for hour in range(60):
        now = ISSUED + hour * HOUR
        new = [i for i in range(200) if ISSUED < FIRST + (i + 1) * HALF <= now]
        fresh = [i for i in new if i not in {r[0] for r in readings}]
        readings += [(i, now) for i in fresh]
        ready = [w for w in waiting if w[1] in fresh]
        waiting = [w for w in waiting if w[1] not in fresh]
        if ready:
            block, valid, *ends = (np.array(c) for c in zip(*ready, strict=True))
            target = values[valid]
            levels.update(*adjust.summarise(block, valid, target, np.stack(ends, axis=1)))
        made.append(adjust.forecast(issued(now), levels, SETUP))
        for step, row in enumerate(made[-1].select(ENDS).iter_rows()):
            if 2 * hour + step < 200:
                waiting.append((step // 12, 2 * hour + step, *row))
    seen = [actual(values[i], FIRST + i * HALF) | {"collected_at": at} for i, at in readings]
    found = adjust.learn(pl.concat(made), frame(seen), SETUP, now)
    np.testing.assert_allclose(found.aim, levels.aim)
    assert not np.allclose(found.aim, PROMISED)


def test_setup_leaves_out_the_locked_period(tmp_path):
    from gridcast.backtest import HOLDOUT

    rows = pl.DataFrame({"origin": [HOLDOUT - HOUR] * 192, "step": [*range(96)] * 2})
    late = pl.col("valid_at") >= HOLDOUT
    rows = rows.with_columns(
        valid_at=pl.Series([HOLDOUT - HOUR] * 96 + [HOLDOUT] * 96), point=pl.lit(100.0)
    ).with_columns(target=pl.when(late).then(900.0).otherwise(105.0))
    content = adjust.save_setup(rows, tmp_path / "r.json")
    assert np.max(content["errors"]) == 5
    assert json.loads((tmp_path / "r.json").read_text()) == content
    assert (content["kind"], content["rate"]) == ("aci", 0.05)


def test_committed_setup_is_usable():
    from pathlib import Path

    path = Path(__file__).parents[1] / "models" / "ranges.json"
    setup = json.loads(path.read_text(encoding="utf-8"))
    table = np.array(setup["errors"])
    assert table.shape == (BLOCKS, len(GRID)) and (np.diff(table, axis=1) >= 0).all()
    assert (offsets(table, np.tile(PROMISED, (BLOCKS, 1)))[:, 0] < -10).all()


def test_trial_is_scored_on_shared_half_hours_and_shown(tmp_path):
    root = tmp_path
    rows = [theirs(100), theirs(100, FIRST + HALF), actual(115), actual(100, FIRST + HALF)]
    now = ISSUED + 3 * HOUR
    store.write(frame(rows), store.live_path(root, "neso", now))
    store.write(issued(), store.forecast_path(root, ISSUED), FORECAST)
    assert scoreboard.ranges_trial(scoreboard.load(root, now), root) is None
    wider = issued().with_columns(low_80=pl.lit(80.0), high_80=pl.lit(120.0))
    store.write(wider, store.forecast_path(root, ISSUED, "adaptive-ranges"), FORECAST)
    found = scoreboard.ranges_trial(scoreboard.load(root, now), root)
    assert found["count"] == 2
    # 5 outside a range of 20, at 10 a unit, for one of the two half-hours.
    assert found["levels"][80]["usual"] == pytest.approx({"held": 0.5, "width": 20, "score": 45})
    assert found["levels"][80]["adjusted"] == pytest.approx({"held": 1, "width": 40, "score": 40})
    assert "| 80% | adjusted | 100% | 40.0 | 40.0 |" in scoreboard.ranges_report(found)
    page = embedded(write(root, tmp_path / "site", now).read_text(encoding="utf-8"))
    assert page["ranges_trial"]["levels"]["80"]["adjusted"]["held"] == 1
