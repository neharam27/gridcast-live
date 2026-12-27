"""Ranges that adjust themselves when recent ones held too often or too rarely.

Each end of a range is a quantile of past errors. Normally its level is fixed: the lower end of an
80% range is the level that 10% of errors were under. Here the level moves after each outcome, so
an end that is missed too often moves out, and one that is hardly ever missed moves in. The two
ends move separately, as forecasts that run too low need more room above and less below.

`aci` is the update of Gibbs & Candes (2021). `laci` is that of Sanchela & Anand (2026), which
gives most weight to misses that came in a cluster. Both were made for one step ahead. Here a
forecast covers 48 hours, so each block of hours ahead has its own levels, and an outcome is used
only once it has been published, up to two days after the forecast. Speeds are per day of
outcomes, so that hourly live forecasts adjust as fast as the six-hourly ones tested here.

Rules set before seeing any result:

1. Of the adaptive candidates, the one with the lowest interval score on issue times in 2025,
   averaged over both levels, is chosen.
2. It replaces the fixed ranges only if, from January to June 2026, its weekly gap is clearly
   smaller (the 95% interval for the cut is above zero) and its interval score is no higher. The
   weekly gap is how far the share held in a week was from the promise.
3. Ranges from recent errors only are a simple comparison. They cannot be chosen, as the live log
   does not yet hold enough errors for them.

That fixed ranges held too rarely in November 2025 and June 2026 was already known.
"""

from datetime import datetime

import numpy as np
import polars as pl

from .backtest import BUCKET_HOURS, HOLDOUT, weekly_gain
from .features import STEPS
from .ranges import FIRST_TEST, KEYS, LEVELS, score, with_scores
from .variants import CONFIRM

ENDS = [f"{end}_{level * 100:.0f}" for level in LEVELS for end in ("low", "high")]
PROMISED = np.array([(1 - level) / 2 for level in LEVELS for _ in ("low", "high")])
WIDEST, NARROWEST = 0.001, 0.5  # limits for the share of outcomes past one end
GRID = np.linspace(0, 1, 1001)
BLOCK = np.arange(STEPS) // (2 * BUCKET_HOURS)
BLOCKS = int(BLOCK.max()) + 1
# From the paper: a day of hourly steps, and a weight that fades by 5% an hour.
WINDOW, FADE, TINY = 1.0, 0.95, 1e-4
MEMORY = 15  # days of outcomes; older ones have a weight of almost nothing
REFERENCE = "fixed"
RATES = (0.02, 0.05, 0.1, 0.2)
RULES = {f"{kind} {rate}": (kind, rate) for kind in ("aci", "laci") for rate in RATES}
RECENT_DAYS = (30, 60, 120)


class Levels:
    """The share of outcomes aimed to fall past each end, for each block of hours ahead."""

    def __init__(self, kind: str, rate: float):
        self.kind, self.rate = kind, rate
        self.aim = np.tile(PROMISED, (BLOCKS, 1))
        self.missed = np.empty((0, BLOCKS, len(ENDS)))
        self.days = np.empty((0, BLOCKS))
        self.severity = np.empty((0, BLOCKS, len(ENDS)))

    def update(self, missed: np.ndarray, days: np.ndarray) -> None:
        """Learn from new outcomes.

        `missed` is the share of them past each end (block, end), and `days` is how many days of
        outcomes there were for each block. Blocks with zero days stay as they are.
        """
        missed = np.where(days[:, None] > 0, missed, 0.0)
        if self.kind == "laci":
            missed = self._clustered(missed, days)
        change = self.rate * days[:, None] * (PROMISED - missed)
        self.aim = np.clip(self.aim + change, WIDEST, NARROWEST)

    def _clustered(self, missed: np.ndarray, days: np.ndarray) -> np.ndarray:
        """Average the recent misses, weighted by how bad the day around each of them was."""
        self.missed = np.concatenate([self.missed, missed[None]])
        self.days = np.concatenate([self.days, days[None]])
        # Days of outcomes that came after each batch.
        age = np.cumsum(self.days[::-1], axis=0)[::-1] - self.days
        window = (self.days * (age < WINDOW))[:, :, None]
        total = np.maximum(window.sum(axis=0), 1e-9)
        local = (window * self.missed).sum(axis=0) / total
        self.severity = np.concatenate([self.severity, np.maximum(local - PROMISED, 0)[None]])
        weight = (24 * self.days * FADE ** (24 * age))[:, :, None] * self.severity
        keep = (age < MEMORY).any(axis=1)
        result = (weight * self.missed).sum(axis=0) / (weight.sum(axis=0) + TINY)
        self.missed, self.days = self.missed[keep], self.days[keep]
        self.severity = self.severity[keep]
        return result


def error_table(steps: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Quantiles of past errors for each block of hours ahead, at every level in GRID."""
    block, result = BLOCK[steps], np.empty((BLOCKS, len(GRID)))
    for b in range(BLOCKS):
        # The same as np.quantile, which is far slower for this many levels.
        ordered = np.sort(errors[block == b])
        result[b] = np.interp(GRID * (len(ordered) - 1), np.arange(len(ordered)), ordered)
    return result


def offsets(table: np.ndarray, aim: np.ndarray) -> np.ndarray:
    """How far each end sits from the forecast (block, end), in the order of ENDS."""
    result = np.empty((BLOCKS, len(ENDS)))
    for b in range(BLOCKS):
        result[b, 0::2] = np.interp(aim[b, 0::2], GRID, table[b])
        result[b, 1::2] = np.interp(1 - aim[b, 1::2], GRID, table[b])
    # A range always holds the forecast itself, and the wider one holds the narrower one.
    result[:, 0::2] = np.minimum.accumulate(np.minimum(result[:, 0::2], 0), axis=1)
    result[:, 1::2] = np.maximum.accumulate(np.maximum(result[:, 1::2], 0), axis=1)
    return result


def summarise(
    block: np.ndarray, valid: np.ndarray, target: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The share of outcomes past each end, and the days of outcomes, for each block."""
    past = np.empty(ends.shape, dtype=bool)
    past[:, 0::2] = target[:, None] < ends[:, 0::2]
    past[:, 1::2] = target[:, None] > ends[:, 1::2]
    missed, days = np.zeros((BLOCKS, len(ENDS))), np.zeros(BLOCKS)
    for b in np.unique(block):
        rows = block == b
        missed[b], days[b] = past[rows].mean(axis=0), len(np.unique(valid[rows])) / 48
    return missed, days


def run(
    table: pl.DataFrame,
    points: pl.DataFrame,
    rules: dict = RULES,
    limit: datetime = HOLDOUT,
) -> pl.DataFrame:
    """Ranges from each rule for every issue time from FIRST_TEST, in the form `ranges` uses.

    Errors are refreshed each month, as for the fixed ranges, so only the levels differ.
    """
    if points["origin"].max() >= limit:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")
    rows = (
        table.select("origin", "step", "valid_at", "target", "target_known_at")
        .join(points.select("origin", "step", "point"), on=["origin", "step"])
        .filter(pl.col("target").is_not_null(), pl.col("point").is_not_nan())
        .sort("origin", "step")
    )
    step, point, target = (rows[c].to_numpy() for c in ("step", "point", "target"))
    origin, valid, known = (
        rows[c].dt.epoch("us").to_numpy() for c in ("origin", "valid_at", "target_known_at")
    )
    error, block = target - point, BLOCK[step]
    month = rows["origin"].dt.truncate("1mo").dt.epoch("us").to_numpy()
    first = int(np.searchsorted(origin, FIRST_TEST.timestamp() * 1e6))
    starts = np.unique(origin[first:], return_index=True)[1] + first
    names = [REFERENCE, *rules, *(f"last {days} days" for days in RECENT_DAYS)]
    levels = {name: Levels(*rule) for name, rule in rules.items()}
    ends = {name: np.full((len(step), len(ENDS)), np.nan) for name in names}
    used = np.zeros(len(step), dtype=bool)
    past, now = None, None
    for start, stop in zip(starts, [*starts[1:], len(step)], strict=True):
        issued, here = origin[start], slice(start, stop)
        if month[start] != now:
            now = month[start]
            seen = known <= now
            past = error_table(step[seen], error[seen])
        # Outcomes of earlier forecasts that were published since the last issue time.
        new = first + np.flatnonzero(~used[first:start] & (known[first:start] <= issued))
        used[new] = True

        def place(name: str, distance: np.ndarray, here: slice = here) -> None:
            ends[name][here] = np.maximum(point[here, None] + distance[block[here]], 0)

        place(REFERENCE, offsets(past, np.tile(PROMISED, (BLOCKS, 1))))
        for name, level in levels.items():
            if len(new):
                level.update(*summarise(block[new], valid[new], target[new], ends[name][new]))
            place(name, offsets(past, level.aim))
        for days in RECENT_DAYS:
            since = np.searchsorted(origin, issued - int(days * 86_400e6))
            seen = since + np.flatnonzero(known[since:start] <= issued)
            recent = error_table(step[seen], error[seen])
            place(f"last {days} days", offsets(recent, np.tile(PROMISED, (BLOCKS, 1))))
    keys = rows.select(KEYS)[first:]
    parts = []
    for name in names:
        for number, level in enumerate(LEVELS):
            low, high = ends[name][first:, 2 * number], ends[name][first:, 2 * number + 1]
            labels = pl.lit(name).alias("method"), pl.lit(level).alias("level")
            parts.append(keys.with_columns(*labels, low=low, high=high))
    return pl.concat(parts)


def weekly_gaps(ranges: pl.DataFrame) -> pl.DataFrame:
    """How far, in points, the share held in each week was from the promise."""
    return (
        with_scores(ranges)
        .group_by("method", "level", origin=pl.col("origin").dt.truncate("1w"))
        .agg(held=pl.col("held").mean())
        .with_columns(gap=100 * (pl.col("held") - pl.col("level")).abs())
        .sort("method", "level", "origin")
    )


def compare(
    ranges: pl.DataFrame, method: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Cuts in the weekly gap and in the interval score against the fixed ranges, in percent."""
    results = []
    scores = with_scores(ranges).rename({"score": "loss"})
    for data in (weekly_gaps(ranges).rename({"gap": "loss"}), scores):
        loss = data.group_by("method", "level", pl.col("origin").dt.truncate("1w")).agg(
            pl.col("loss").mean()
        )
        wide = loss.pivot("method", index=["origin", "level"], values="loss")
        results.append(weekly_gain(wide, pl.col(method), pl.col(REFERENCE)))
    return results[0], results[1]


def decide(ranges: pl.DataFrame) -> tuple[str, bool, tuple, tuple]:
    """The chosen candidate, whether it replaces the fixed ranges, and its gains in 2026."""
    earlier = ranges.filter(pl.col("origin") < CONFIRM, pl.col("method").is_in(list(RULES)))
    later = ranges.filter(pl.col("origin") >= CONFIRM)
    means = score(earlier).group_by("method").agg(pl.col("score").mean())
    chosen = means.sort("score", "method")["method"][0]
    gap, loss = compare(later, chosen)
    return chosen, gap[1] > 0 and loss[0] >= 0, gap, loss


def report(ranges: pl.DataFrame) -> str:
    """The results as Markdown, ending with what the rules lead to."""
    lines = [
        f"Issue times from {ranges['origin'].min():%Y-%m-%d} to "
        f"{ranges['origin'].max():%Y-%m-%d}. Widths and scores in gCO2/kWh. The weekly gap is how "
        "far the share held in a week was from the promise, on average. Numbers after `aci` and "
        "`laci` are speeds per day."
    ]
    period = pl.when(pl.col("origin") < CONFIRM).then(pl.lit("early")).otherwise(pl.lit("late"))
    split = {
        (r["group"], r["method"], r["level"]): r["score"]
        for r in score(ranges, period).iter_rows(named=True)
    }
    monthly = score(ranges, pl.col("origin").dt.strftime("%Y-%m"))
    gaps = weekly_gaps(ranges).group_by("method", "level").agg(pl.col("gap").mean())
    for level in LEVELS:
        lines += [
            "",
            f"## {level:.0%} ranges",
            "",
            "| Method | Held | Lowest month | Highest month | Weekly gap | Width "
            "| Score 2025 | Score Jan-Jun 2026 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in score(ranges).filter(level=level).iter_rows(named=True):
            name = row["method"]
            held = monthly.filter(level=level, method=name)["coverage"]
            gap = gaps.filter(level=level, method=name)["gap"][0]
            lines.append(
                f"| {name} | {row['coverage']:.1%} | {held.min():.0%} | {held.max():.0%} "
                f"| {gap:.1f} | {row['width']:.1f} | {split['early', name, level]:.1f} "
                f"| {split['late', name, level]:.1f} |"
            )
    chosen, replace, gap, loss = decide(ranges)

    def text(gain: tuple[float, float, float]) -> str:
        return f"{gain[0]:.1f}% ({gain[1]:.1f} to {gain[2]:.1f})"

    lines += [
        "",
        f"Lowest interval score in 2025: {chosen}. From January to June 2026 it cut the weekly gap "
        f"of the fixed ranges by {text(gap)} and their interval score by {text(loss)}, so it "
        + ("replaces them." if replace else "does not replace them."),
    ]
    return "\n".join(lines) + "\n"
