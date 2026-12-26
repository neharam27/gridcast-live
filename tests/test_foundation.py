from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from test_features import HALF, HOUR, ORIGIN, carbon, world

from gridcast.backtest import HOLDOUT
from gridcast.foundation import QUANTILES, backtest, predict, report, run, windows
from gridcast.schema import frame

CONTEXT = 96


class Tensor:
    """Enough of a PyTorch tensor for these tests, which run without PyTorch."""

    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        return Tensor(self.values[key])

    def float(self):
        return self

    cpu = float

    def numpy(self):
        return self.values


class Repeat:
    """Forecasts the last reading plus the step number, and records how it was called."""

    def __init__(self):
        self.calls = []

    def predict_quantiles(self, items, prediction_length, quantile_levels, **options):
        self.calls.append(options | {"steps": prediction_length, "items": len(items)})
        spread = 10 * (np.array(quantile_levels) - 0.5)
        steps = np.arange(prediction_length)[:, None]
        return [Tensor((i["target"][-1] + steps + spread)[None]) for i in items], None


def window(data, origin=ORIGIN, **options):
    ((found, gap, item),) = windows(data, [origin], CONTEXT, **options)
    assert found == origin
    return gap, item


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


@pytest.mark.parametrize("minutes", [0, 38, 360])
def test_input_is_identical_when_the_future_does_not_exist(minutes):
    origin, data = ORIGIN + timedelta(minutes=minutes), world()
    gap, item = window(data, origin)
    gap_known, known = window(data.filter(pl.col("known_at") <= origin), origin)
    assert gap == gap_known
    assert np.array_equal(item["target"], known["target"], equal_nan=True)
    for part in ("past_covariates", "future_covariates"):
        assert same(item[part], known[part])
    assert not np.isnan(item["future_covariates"]["wind_forecast"][:4]).all()  # not vacuous


def test_series_ends_at_the_last_known_reading():
    data = world()
    gap, item = window(data)
    # A reading is known 30 minutes after its half-hour ends, so 11:30 is not known at 12:00.
    assert gap == 1
    value = data.filter(pl.col("series") == "carbon_actual", pl.col("valid_at") == ORIGIN - HOUR)
    assert item["target"][-1] == value["value"].item()
    assert len(item["target"]) == CONTEXT - 1
    assert {len(v) for v in item["past_covariates"].values()} == {CONTEXT - 1}
    assert {len(v) for v in item["future_covariates"].values()} == {96 + 1}


def test_forecast_starts_at_the_next_half_hour_after_dropping_the_gap():
    model = Repeat()
    table = run(model, world(), [ORIGIN], context=CONTEXT)
    _, item = window(world())
    assert table["step"].to_list() == list(range(96))
    assert table["point"][0] == item["target"][-1] + 1
    ends = table.select("low_95", "low_80", "point", "high_80", "high_95").to_numpy()
    assert (np.diff(ends, axis=1) >= 0).all()


def test_batches_never_share_information_between_issue_times():
    model = Repeat()
    times = [ORIGIN, ORIGIN + 6 * HOUR, ORIGIN + 12 * HOUR]
    together = run(model, world(), times, context=CONTEXT)
    assert [call["cross_learning"] for call in model.calls] == [False]
    assert model.calls[0]["items"] == 3
    alone = pl.concat([run(Repeat(), world(), [t], context=CONTEXT) for t in times])
    assert together.equals(alone)


def test_locked_holdout_is_refused():
    with pytest.raises(ValueError, match="reserved"):
        backtest(Repeat(), world(), ORIGIN, HOLDOUT + HOUR)


def test_report_compares_only_rows_every_model_covers():
    times = [ORIGIN + 6 * i * HOUR for i in range(4)]
    keys = pl.DataFrame({"origin": times}).join(
        pl.DataFrame({"step": range(96)}, schema={"step": pl.Int16}), how="cross"
    )

    def around(point, half=10.0):
        ends = {"low_80": -half, "high_80": half, "low_95": -2 * half, "high_95": 2 * half}
        return keys.with_columns(point=pl.lit(point), **{k: point + v for k, v in ends.items()})

    ours = keys.with_columns(valid_at=pl.col("origin"), target=100.0, hybrid=110.0)
    trained = pl.concat(
        keys.with_columns(
            target=100.0, method=pl.lit("fixed"), level=level, low=95.0, high=115.0
        ).drop("point", strict=False)
        for level in (0.8, 0.95)
    )
    text = report({"a": around(105.0), "b": around(120.0).head(96)}, ours, trained)
    assert "96 forecast half-hours" in text  # "b" covers one issue time only
    assert "| a | 5.0 | 5.0 | +5.0 | 50.0% (50.0 to 50.0) |" in text
    assert "| b | 20.0 | 20.0 | +20.0 | -100.0% (-100.0 to -100.0) |" in text
    assert "| a | 80% | 100.0% | 20.0 | 20.0 |" in text
    assert "| b | 80% | 0.0% | 20.0 | 120.0 |" in text


def test_covariates_can_be_left_out():
    _, item = window(world(), use_covariates=False)
    assert list(item) == ["target"]


def test_issue_times_without_recent_readings_are_skipped():
    old = [carbon(100, ORIGIN - 40 * HOUR + i * HALF) for i in range(4)]
    assert list(windows(frame(old), [ORIGIN], CONTEXT)) == []


def test_real_model_ignores_the_rest_of_the_batch():
    """Runs only where a Chronos model has been downloaded."""
    hub = pytest.importorskip("huggingface_hub")
    name = "amazon/chronos-3-small"
    if not isinstance(hub.try_to_load_from_cache(name, "model.safetensors"), str):
        pytest.skip("model not downloaded")
    pytest.importorskip("chronos")  # slow to load, so only once it is needed
    from gridcast.foundation import load

    pipeline = load(name, "cpu")
    wave = 100 + 50 * np.sin(np.arange(1100) * 2 * np.pi / 48, dtype=np.float32)
    first, second = {"target": wave}, {"target": 3 * wave[::-1].copy()}
    alone = predict(pipeline, [first], 4, 8)
    together = predict(pipeline, [first, second], 4, 8)
    assert alone.shape == (1, 4, len(QUANTILES))
    np.testing.assert_allclose(alone[0], together[0], rtol=1e-3)
