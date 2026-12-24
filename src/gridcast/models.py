"""Forecasting models. Each takes training rows and rows to predict, and returns predictions."""

import lightgbm as lgb
import numpy as np
import polars as pl

# Everything else in the feature table is an input.
NOT_INPUTS = ("origin", "valid_at", "target", "target_known_at")
SEED = 7


def inputs(table: pl.DataFrame) -> list[str]:
    return [name for name in table.columns if name not in NOT_INPUTS]


def last_value(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    return test["carbon_last"].to_numpy()


def same_time(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    return test["carbon_same_time"].to_numpy()


def _design(table: pl.DataFrame) -> np.ndarray:
    """Numeric inputs, with the clock and calendar as smooth cycles."""
    cyclic = {"local_hour": 24, "weekday": 7, "month": 12}
    plain = [name for name in inputs(table) if name not in (*cyclic, "step")]
    waves = [
        wave(2 * np.pi * k * pl.col(name) / period).alias(f"{wave.__name__}{k}_{name}")
        for name, period in cyclic.items()
        for k in (1, 2)
        for wave in (pl.Expr.sin, pl.Expr.cos)
    ]
    return table.select(*(pl.col(name).cast(pl.Float64) for name in plain), *waves).to_numpy()


def linear(train: pl.DataFrame, test: pl.DataFrame, penalty: float = 1.0) -> np.ndarray:
    """Ridge regression, fitted separately for each three hours ahead."""
    result = np.full(test.height, np.nan)
    train_block, test_block = (t["step"].to_numpy() // 6 for t in (train, test))
    train_x, test_x, y = _design(train), _design(test), train["target"].to_numpy()
    for block in np.unique(test_block):
        rows, wanted = train_block == block, test_block == block
        x = train_x[rows]
        known = ~np.isnan(x)
        count = np.maximum(known.sum(axis=0), 1)
        mean = np.where(known, x, 0).sum(axis=0) / count
        spread = np.sqrt((np.where(known, x - mean, 0) ** 2).sum(axis=0) / count)
        spread[spread < 1e-9] = 1

        def scale(values, mean=mean, spread=spread):
            return np.nan_to_num((values - mean) / spread)  # a missing input becomes the mean

        x, centre = scale(x), y[rows].mean()
        weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (y[rows] - centre))
        result[wanted] = scale(test_x[wanted]) @ weights + centre
    return result


LIGHTGBM = {
    "objective": "l1",  # the score is absolute error
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,  # the backtest runs several months at once
    "verbosity": -1,
}


def lightgbm(train: pl.DataFrame, test: pl.DataFrame, rounds: int = 400) -> np.ndarray:
    names = inputs(train)
    x = train.select(names).cast(pl.Float32).to_numpy()
    data = lgb.Dataset(x, train["target"].to_numpy(), feature_name=names)
    model = lgb.train(LIGHTGBM, data, rounds)
    return model.predict(test.select(names).cast(pl.Float32).to_numpy())


def hybrid(train: pl.DataFrame, test: pl.DataFrame, rounds: int = 400) -> np.ndarray:
    """A linear forecast, with LightGBM correcting its errors.

    Trees average over similar cases, so alone they follow the latest reading poorly and cannot go
    beyond levels seen in training. The linear part does both.
    """
    fitted = linear(train, pl.concat([train.drop("target"), test], how="diagonal"))
    in_sample, forecast = fitted[: train.height], fitted[train.height :]
    errors = train.with_columns(target=pl.col("target") - pl.Series(in_sample))
    return forecast + lightgbm(errors, test, rounds)


MODELS = {
    "last value": last_value,
    "same time": same_time,
    "linear": linear,
    "lightgbm": lightgbm,
    "hybrid": hybrid,
}
