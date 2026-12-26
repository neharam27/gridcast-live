"""Zero-shot forecasts from Chronos, a time-series model pretrained on other data.

Unlike the project's own models it is not trained here. For each issue time it reads the recent
past and continues it. Everything it reads is looked up as it stood at that moment.
"""

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from .backtest import HOLDOUT
from .backtest import report as score_report
from .features import DAY, HALF_HOUR, HOUR, STEPS, TIME, _lookup
from .features import origins as issue_times
from .holidays import is_holiday
from .quality import clean
from .ranges import LEVELS
from .ranges import score as range_score
from .sources.openmeteo import SITES, VARIABLES

CONTEXT = 2048  # half-hours of history, about six weeks
QUANTILES = [0.025, 0.1, 0.5, 0.9, 0.975]
ENDS = ["low_95", "low_80", "point", "high_80", "high_95"]
# Chronos-3 was trained on data up to 15 January 2025, so it has not seen this period.
FIRST_TEST = datetime(2025, 2, 1, tzinfo=UTC)
TRAINED = "trained hybrid"
MAX_GAP = 48  # half-hours between the last reading and the forecast


def covariates(data: pl.DataFrame, grid: pl.DataFrame) -> pl.DataFrame:
    """What was known at `origin` about each time `at`: grid forecasts, weather and calendar."""
    half, hour = pl.col("at"), pl.col("at").dt.truncate("1h")

    def look(series: str, at: pl.Expr) -> pl.Series:
        return _lookup(data, grid, series, at)["value"]

    columns = {
        "demand_forecast": look("demand_forecast", half),
        "wind_forecast": look("wind_forecast", hour),
    }
    for variable in VARIABLES:
        # Open-Meteo's radiation is the mean of the hour before its timestamp.
        at = hour + HOUR if variable == "shortwave_radiation" else hour
        sites = pl.DataFrame({site: look(f"{variable}@{site}", at) for site in SITES})
        columns[variable] = sites.mean_horizontal()  # one series each, to fit in memory
    day = pl.col("at").dt.convert_time_zone("Europe/London").dt.date()
    return grid.with_columns(
        **columns, day_off=(is_holiday(day) | (day.dt.weekday() > 5)).cast(pl.Float64)
    )


def windows(
    data: pl.DataFrame, origins: list[datetime], context: int = CONTEXT, use_covariates: bool = True
) -> Iterator[tuple[datetime, int, dict]]:
    """For each origin: the gap since the last reading, and the model's input.

    Readings arrive late, so the series ends a little before the origin. The model also forecasts
    that gap, which is then thrown away.
    """
    issues = pl.DataFrame({"origin": sorted(set(origins))}, schema={"origin": TIME})
    first = pl.col("origin").dt.offset_by("30m").dt.offset_by("-1us").dt.truncate("30m")
    offsets = pl.DataFrame({"offset": range(-context, STEPS)}, schema={"offset": pl.Int32})
    grid = issues.join(offsets, how="cross", maintain_order="left_right").with_columns(
        at=first + pl.col("offset") * HALF_HOUR
    )
    grid = grid.with_columns(
        target=_lookup(data, grid, "carbon_actual", pl.col("at"))["value"].cast(pl.Float32)
    )
    if use_covariates:
        grid = covariates(data, grid)
    names = [name for name in grid.columns if name not in ("origin", "offset", "at", "target")]
    for (origin,), rows in grid.group_by("origin", maintain_order=True):
        target = rows["target"].to_numpy()[:context]
        known = np.flatnonzero(~np.isnan(target))
        if not len(known) or context - 1 - known[-1] > MAX_GAP:
            continue
        end = known[-1] + 1
        item = {"target": target[:end]}
        if names:
            values = {name: rows[name].cast(pl.Float32).to_numpy() for name in names}
            # A series with no value at all would tell the model nothing.
            values = {n: v for n, v in values.items() if not np.isnan(v[:end]).all()}
            item["past_covariates"] = {name: value[:end] for name, value in values.items()}
            item["future_covariates"] = {name: value[end:] for name, value in values.items()}
        yield origin, context - end, item


def load(name: str, device: str = "cuda", revision: str | None = None):
    import chronos

    kind = chronos.Chronos3Pipeline if "chronos-3" in name else chronos.Chronos2Pipeline
    return kind.from_pretrained(name, device_map=device, revision=revision)


def predict(pipeline, items: list[dict], steps: int, batch_size: int) -> np.ndarray:
    """Quantiles, shaped (items, steps, quantiles).

    `cross_learning` must stay off. It lets the items in a batch share information, and here they
    are different issue times, so earlier forecasts would see later data.
    """
    quantiles, _ = pipeline.predict_quantiles(
        items,
        prediction_length=steps,
        quantile_levels=QUANTILES,
        batch_size=batch_size,
        cross_learning=False,
    )
    return np.stack([q[0].float().cpu().numpy() for q in quantiles])


def run(
    pipeline,
    data: pl.DataFrame,
    origins: list[datetime],
    use_covariates: bool = True,
    batch_size: int = 64,
    context: int = CONTEXT,
    chunk: int = 60,
) -> pl.DataFrame:
    """Forecasts for each origin: step, point and range ends."""
    keep = pl.col("series").is_in(["carbon_actual", "demand_forecast", "wind_forecast"])
    data = clean(data.filter(keep | pl.col("series").str.contains("@", literal=True)))
    origins, tables = sorted(set(origins)), []
    for i in range(0, len(origins), chunk):
        part = origins[i : i + chunk]
        # Older rows cannot be in any window, and dropping them keeps the lookups fast.
        near = data.filter(
            pl.col("valid_at").is_between(
                part[0] - (context + 2) * HALF_HOUR, part[-1] + timedelta(hours=STEPS / 2) + DAY
            )
        )
        groups: dict[tuple, list] = {}
        for origin, gap, item in windows(near, part, context, use_covariates):
            key = gap, tuple(item.get("past_covariates", ()))
            groups.setdefault(key, []).append((origin, item))
        for (gap, _), members in groups.items():
            values = predict(pipeline, [item for _, item in members], STEPS + gap, batch_size)
            for (origin, _), value in zip(members, values[:, gap:], strict=True):
                table = pl.DataFrame(np.maximum(value, 0), schema=ENDS, orient="row")
                tables.append(
                    table.select(
                        pl.lit(origin).cast(TIME).alias("origin"),
                        pl.int_range(STEPS, dtype=pl.Int16).alias("step"),
                        pl.all().cast(pl.Float64),
                    )
                )
        print(f"{part[-1]:%Y-%m-%d}: {min(i + chunk, len(origins))} of {len(origins)}", flush=True)
    if not tables:
        raise ValueError(f"No carbon reading in the {MAX_GAP // 2} hours before any issue time")
    return pl.concat(tables).sort("origin", "step")


def backtest(
    pipeline,
    data: pl.DataFrame,
    start: datetime = FIRST_TEST,
    end: datetime = HOLDOUT,
    every: int = 1,
    **options,
) -> pl.DataFrame:
    """Forecast from every issue time in [start, end). `every` keeps one in that many."""
    if end > HOLDOUT:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")
    return run(pipeline, data, issue_times(start, end)[::every], **options)


def report(forecasts: dict[str, pl.DataFrame], ours: pl.DataFrame, ranges: pl.DataFrame) -> str:
    """Compare zero-shot forecasts with the trained model, on rows they all cover.

    `ours` is the backtest table and `ranges` the trained model's ranges.
    """
    keys = ["origin", "step"]
    rows = ours.select(*keys, "valid_at", "target", pl.col("hybrid").alias(TRAINED))
    for name, table in forecasts.items():
        rows = rows.join(table.select(*keys, pl.col("point").alias(name)), on=keys)
    lines = [
        "Zero-shot: these pretrained models were given recent history but never trained on this "
        "problem. The trained hybrid is the project's own model.",
        "",
        score_report(rows, TRAINED).rstrip(),
    ]

    parts = []
    trained = ranges.filter(pl.col("method") == "fixed")
    for name, table in forecasts.items():
        for level in LEVELS:
            low, high = (pl.col(f"{end}_{level * 100:.0f}") for end in ("low", "high"))
            labels = pl.lit(name).alias("method"), pl.lit(level).alias("level")
            parts.append(table.select(*keys, *labels, low=low, high=high))
    known = trained.select(*keys, "level", "target").unique()
    both = pl.concat(
        [
            *(part.join(known, on=[*keys, "level"]) for part in parts),
            trained.with_columns(method=pl.lit(TRAINED)).select(
                *keys, "method", "level", "low", "high", "target"
            ),
        ],
        how="diagonal",
    )
    # Every model must cover a row for it to count.
    complete = pl.col("method").n_unique().over(*keys, "level") == len(forecasts) + 1
    both = both.filter(complete)
    lines += [
        "",
        f"Ranges, from {both['origin'].min():%Y-%m-%d}:",
        "",
        "| Model | Range | Held | Width | Interval score |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in range_score(both).sort("level", "score").iter_rows(named=True):
        lines.append(
            f"| {row['method']} | {row['level']:.0%} | {row['coverage']:.1%} "
            f"| {row['width']:.1f} | {row['score']:.1f} |"
        )
    return "\n".join(lines) + "\n"
