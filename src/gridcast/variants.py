"""Test ways to stop the hybrid from forecasting impossibly low values.

The problem was found by looking at the whole backtest: where the hybrid says less than 40, the
outcome is usually much higher, as some gas plants always run. The linear part has no such limit.

Rules set before testing any fix:

1. The candidate with the lowest error on issue times in 2025 is chosen.
2. It replaces the hybrid only if it also clearly beats it from January to June 2026, meaning that
   the 95% interval for the cut in error is above zero, and if its low forecasts are less biased.
"""

from datetime import UTC, datetime

import numpy as np
import polars as pl

from .backtest import KEYS, comparable, improvement, score
from .models import fit_hybrid

CONFIRM = datetime(2026, 1, 1, tzinfo=UTC)
LOW = 40  # gCO2/kWh
REFERENCE = "hybrid"


def lowest(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    """The level that 1% of past readings were under."""
    return np.full(test.height, train["target"].quantile(0.01))


CANDIDATES = {
    "floor": lowest,  # `add_reference` turns this into the hybrid, never below that level
    "trees see line": lambda a, b: fit_hybrid(a, show_line=True).predict(b),
    "log line": lambda a, b: fit_hybrid(a, log=True).predict(b),
    "log line, trees see it": lambda a, b: fit_hybrid(a, log=True, show_line=True).predict(b),
}


def add_reference(rows: pl.DataFrame, backtest: pl.DataFrame) -> pl.DataFrame:
    """Add the hybrid's forecasts from the same backtest, and apply the floor to them."""
    known = backtest.select("origin", "step", REFERENCE)
    rows = rows.join(known, on=["origin", "step"], how="left", maintain_order="left")
    return rows.with_columns(floor=pl.max_horizontal("floor", pl.col(REFERENCE).fill_nan(None)))


def low_bias(rows: pl.DataFrame, model: str) -> tuple[int, float]:
    """How many forecasts were very low, and how far off they were on average."""
    low = rows.filter(pl.col(model) < LOW)
    return low.height, (low[model] - low["target"]).mean() if low.height else 0.0


def decide(rows: pl.DataFrame) -> tuple[str, bool, tuple[float, float, float]]:
    """The chosen candidate, whether it replaces the hybrid, and its gain in the later period."""
    rows = comparable(rows)
    earlier, later = (
        rows.filter(test) for test in (pl.col("origin") < CONFIRM, pl.col("origin") >= CONFIRM)
    )
    candidates = [name for name in rows.columns if name not in (*KEYS, REFERENCE)]
    errors = {name: (earlier[name] - earlier["target"]).abs().mean() for name in candidates}
    chosen = min(errors, key=errors.get)
    gain = improvement(later, chosen, REFERENCE)
    fairer = abs(low_bias(later, chosen)[1]) < abs(low_bias(later, REFERENCE)[1])
    return chosen, gain[1] > 0 and fairer, gain


def report(rows: pl.DataFrame) -> str:
    rows = comparable(rows)
    lines = [
        "Fixes for forecasts that are impossibly low. Errors in gCO2/kWh.",
        "",
        f"| Model | MAE 2025 | MAE Jan-Jun 2026 | RMSE | Forecasts under {LOW} | Their bias |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    period = pl.when(pl.col("origin") < CONFIRM).then(pl.lit("early")).otherwise(pl.lit("late"))
    split = {(r["group"], r["model"]): r["mae"] for r in score(rows, period).iter_rows(named=True)}
    for row in score(rows).sort("mae").iter_rows(named=True):
        name = row["model"]
        count, bias = low_bias(rows, name)
        lines.append(
            f"| {name} | {split['early', name]:.2f} | {split['late', name]:.2f} "
            f"| {row['rmse']:.2f} | {count:,} | {bias:+.1f} |"
        )
    chosen, replace, (middle, low, high) = decide(rows)
    lines += [
        "",
        f"Lowest error in 2025: {chosen}. From January to June 2026 it cut the hybrid's error by "
        f"{middle:.1f}% ({low:.1f} to {high:.1f}), so it "
        + ("replaces the hybrid." if replace else "does not replace the hybrid."),
    ]
    return "\n".join(lines) + "\n"
