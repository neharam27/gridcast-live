"""The model-ready table: one row per forecast issue time and half-hour ahead.

Every input is looked up as it stood at `origin`, the moment the forecast is issued. History and
live snapshots go through the same code, so a model sees the same columns in both.
"""

from datetime import datetime, timedelta

import polars as pl

from .holidays import SUNDAY, is_festive, is_holiday
from .quality import clean
from .schema import SCHEMA
from .sources.openmeteo import SITES, VARIABLES

HALF_HOUR = timedelta(minutes=30)
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
STEPS = 96  # 48 hours
ORIGIN_HOURS = (0, 6, 12, 18)  # UTC; the backfill keeps a demand forecast issued before each
FUELS = {
    "gen_wind": "wind",
    "gen_gas": "ccgt",
    "gen_nuclear": "nuclear",
    "gen_biomass": "biomass",
    "gen_coal": "coal",
    "gen_imports": "int",  # every interconnector, exports counting as negative
}
TIME = SCHEMA["valid_at"]


def origins(start: datetime, end: datetime) -> list[datetime]:
    """Issue times in [start, end)."""
    times = pl.datetime_range(start, end, "1h", closed="left", eager=True)
    return times.filter(times.dt.hour().is_in(ORIGIN_HOURS)).to_list()


def _lookup(data: pl.DataFrame, grid: pl.DataFrame, series: str, at: pl.Expr) -> pl.DataFrame:
    """The latest value of `series` for time `at` that was known at each row's `origin`."""
    versions = (
        data.filter(pl.col("series") == series)
        .sort("known_at", "collected_at")
        .unique(["valid_at", "known_at"], keep="last", maintain_order=True)
        .select(pl.col("valid_at").alias("_at"), "known_at", "value")
    )
    return grid.with_columns(_at=at).join_asof(
        versions,
        left_on="origin",
        right_on="known_at",
        by="_at",
        strategy="backward",
        check_sortedness=False,  # both sides are sorted; polars cannot verify it within groups
    )


def _recent(data: pl.DataFrame, issues: pl.DataFrame, series: str, every, back) -> pl.DataFrame:
    """Known readings of `series` in the `back` before each origin."""
    ages = pl.DataFrame({"_age": [every * i for i in range(back // every + 1)]})
    grid = issues.join(ages, how="cross", maintain_order="left")
    at = pl.col("origin").dt.truncate("30m") - pl.col("_age")
    return _lookup(data, grid, series, at).filter(pl.col("value").is_not_null())


def _carbon(data: pl.DataFrame, issues: pl.DataFrame) -> pl.DataFrame:
    known = _recent(data, issues, "carbon_actual", HALF_HOUR, DAY)
    last = pl.col("value").sort_by("_at").last()
    summary = known.group_by("origin").agg(
        carbon_last=last,
        carbon_last_age=(pl.col("origin").first() - pl.col("_at").max()) / HOUR,
        carbon_day_mean=pl.col("value").mean(),
    )
    return issues.join(summary, on="origin", how="left", maintain_order="left")


def _generation(data: pl.DataFrame, issues: pl.DataFrame) -> pl.DataFrame:
    """Mean output over the newest half-hour of readings.

    History has half-hourly averages (FUELHH) and live data has five-minute readings (FUELINST).
    Averaging the newest 30 minutes gives the same quantity from either.
    """
    names = data.filter(pl.col("series").str.starts_with("fuel"))["series"].unique().sort()
    tables = []
    for dataset in ("fuelhh", "fuelinst"):
        parts = [
            _recent(data, issues, name, timedelta(minutes=5), 3 * HOUR).select(
                "origin", "_at", "value", pl.lit(name.removeprefix(f"{dataset}_")).alias("fuel")
            )
            for name in names
            if name.startswith(f"{dataset}_")
        ]
        if not parts:
            continue
        readings = pl.concat(parts)
        newest = pl.col("_at").max().over("origin")
        means = (
            readings.filter(pl.col("_at") > newest - HALF_HOUR)
            .group_by("origin", "fuel")
            .agg(pl.col("value").mean())
        )
        tables.append(
            means.group_by("origin").agg(
                pl.col("value").filter(pl.col("fuel").str.starts_with(fuel)).sum().alias(column)
                for column, fuel in FUELS.items()
            )
        )
    empty = pl.DataFrame(schema={"origin": TIME} | dict.fromkeys(FUELS, pl.Float64))
    # Where both datasets cover an issue time, the first (FUELHH) wins.
    merged = pl.concat([empty, *tables]).unique("origin", keep="first", maintain_order=True)
    return issues.join(merged, on="origin", how="left", maintain_order="left")


def build(data: pl.DataFrame, issue_times: list[datetime], steps: int = STEPS) -> pl.DataFrame:
    """Build the table from observations in the shared schema.

    `target` is the outcome, and `target_known_at` is when it could be seen. Use `training_rows`
    to pick rows whose outcome was already known.
    """
    data = clean(data)
    issues = pl.DataFrame({"origin": sorted(set(issue_times))}, schema={"origin": TIME})
    state = _carbon(data, issues).join(
        _generation(data, issues), on="origin", how="left", maintain_order="left"
    )

    ahead = pl.DataFrame({"step": range(steps)}, schema={"step": pl.Int16})
    first = pl.col("origin").dt.offset_by("30m").dt.offset_by("-1us").dt.truncate("30m")
    table = state.join(ahead, how="cross", maintain_order="left_right").with_columns(
        valid_at=first + pl.col("step") * HALF_HOUR
    )
    local = pl.col("valid_at").dt.convert_time_zone("Europe/London")
    table = table.with_columns(
        local_hour=local.dt.hour() + local.dt.minute() / 60,
        # A holiday counts as a Sunday. There are too few to learn a pattern of their own.
        weekday=pl.when(is_holiday(local.dt.date()))
        .then(pl.lit(SUNDAY, pl.Int8))
        .otherwise(local.dt.weekday()),
        month=local.dt.month(),
        festive=is_festive(local.dt.date()).cast(pl.Int8),
    )

    valid, hour = pl.col("valid_at"), pl.col("valid_at").dt.truncate("1h")

    def add(name: str, series: str, at: pl.Expr) -> None:
        nonlocal table
        table = table.with_columns(_lookup(data, table, series, at)["value"].alias(name))

    # Yesterday's value at the same time is not known yet for later steps, so step back a day.
    for days in (1, 2, 3, 7):
        add(f"_{days}", "carbon_actual", valid - days * DAY)
    table = table.with_columns(
        carbon_same_time=pl.coalesce("_1", "_2", "_3"), carbon_week_ago=pl.col("_7")
    ).drop("_1", "_2", "_3", "_7")

    add("demand_forecast", "demand_forecast", valid)
    add("wind_forecast", "wind_forecast", hour)
    for variable in VARIABLES:
        # Open-Meteo's radiation is the mean of the hour before its timestamp.
        at = hour + HOUR if variable == "shortwave_radiation" else hour
        for site in SITES:
            add(f"{variable}_{site}", f"{variable}@{site}", at)

    outcome = (
        data.filter(pl.col("series") == "carbon_actual")
        .sort("known_at", "collected_at")
        .unique("valid_at", keep="last", maintain_order=True)
        .select("valid_at", target="value", target_known_at="known_at")
    )
    return table.join(outcome, on="valid_at", how="left", maintain_order="left")


def training_rows(table: pl.DataFrame, when: datetime) -> pl.DataFrame:
    """Rows a model trained at `when` could have learned from."""
    return table.filter(pl.col("target").is_not_null(), pl.col("target_known_at") <= when)
