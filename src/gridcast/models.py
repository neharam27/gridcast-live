"""Forecasting models. `MODELS` maps names to functions of training rows and rows to predict."""

from dataclasses import dataclass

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


HIGHEST = 1000  # gCO2/kWh, about that of a grid run on coal alone
STEPS_PER_BLOCK = 6  # one linear model for each three hours ahead


@dataclass
class Linear:
    """Fitted ridge regressions, one per block of steps.

    With `log`, they were fitted to the logarithm, so effects multiply and a forecast nears zero
    without crossing it.
    """

    blocks: dict[int, dict[str, np.ndarray]]
    log: bool = False

    def predict(self, table: pl.DataFrame) -> np.ndarray:
        x, block = _design(table), table["step"].to_numpy() // STEPS_PER_BLOCK
        result = np.full(table.height, np.nan)
        for key in np.unique(block):
            fit, rows = self.blocks[int(key)], block == key
            # A missing input becomes the training mean.
            scaled = np.nan_to_num((x[rows] - fit["mean"]) / fit["spread"])
            result[rows] = scaled @ fit["weights"] + fit["centre"]
        return np.exp(np.minimum(result, np.log(HIGHEST))) if self.log else result


def fit_linear(train: pl.DataFrame, penalty: float = 1.0, log: bool = False) -> Linear:
    x_all, y_all = _design(train), train["target"].to_numpy()
    if log:
        y_all = np.log(np.maximum(y_all, 1))
    block, blocks = train["step"].to_numpy() // STEPS_PER_BLOCK, {}
    for key in np.unique(block):
        x, y = x_all[block == key], y_all[block == key]
        known = ~np.isnan(x)
        count = np.maximum(known.sum(axis=0), 1)
        mean = np.where(known, x, 0).sum(axis=0) / count
        spread = np.sqrt((np.where(known, x - mean, 0) ** 2).sum(axis=0) / count)
        spread[spread < 1e-9] = 1
        x, centre = np.nan_to_num((x - mean) / spread), y.mean()
        weights = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (y - centre))
        fit = {"mean": mean, "spread": spread, "weights": weights, "centre": np.array(centre)}
        blocks[int(key)] = fit
    return Linear(blocks, log)


def linear(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    return fit_linear(train).predict(test)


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


def _matrix(table: pl.DataFrame, names: list[str]) -> np.ndarray:
    return table.select(names).cast(pl.Float32).to_numpy()


def fit_trees(train: pl.DataFrame, rounds: int = 400) -> lgb.Booster:
    names = inputs(train)
    data = lgb.Dataset(_matrix(train, names), train["target"].to_numpy(), feature_name=names)
    return lgb.train(LIGHTGBM, data, rounds)


def lightgbm(train: pl.DataFrame, test: pl.DataFrame, rounds: int = 400) -> np.ndarray:
    return fit_trees(train, rounds).predict(_matrix(test, inputs(train)))


@dataclass
class Hybrid:
    """A linear forecast, with LightGBM correcting its errors.

    Trees average over similar cases, so alone they follow the latest reading poorly and cannot go
    beyond levels seen in training. The linear part does both.

    The trees also have the linear forecast as an input, named `line`. They learn where it is
    usually wrong, for example when it is impossibly low. `variants` tested it against others.
    """

    inputs: list[str]
    linear: Linear
    trees: lgb.Booster

    def predict(self, table: pl.DataFrame) -> np.ndarray:
        table = table.select(self.inputs)  # fixes the column order, and fails if one is absent
        line = self.linear.predict(table)
        table = table.with_columns(line=pl.Series(line))
        return line + self.trees.predict(_matrix(table, self.trees.feature_name()))


def fit_hybrid(
    train: pl.DataFrame, rounds: int = 400, log: bool = False, show_line: bool = True
) -> Hybrid:
    linear = fit_linear(train, log=log)
    line = pl.Series(linear.predict(train))
    errors = train.with_columns(target=pl.col("target") - line)
    if show_line:
        errors = errors.with_columns(line=line)
    return Hybrid(inputs(train), linear, fit_trees(errors, rounds))


def hybrid(train: pl.DataFrame, test: pl.DataFrame, rounds: int = 400) -> np.ndarray:
    return fit_hybrid(train, rounds).predict(test)


MODELS = {
    "last value": last_value,
    "same time": same_time,
    "linear": linear,
    "lightgbm": lightgbm,
    "hybrid": hybrid,
}
