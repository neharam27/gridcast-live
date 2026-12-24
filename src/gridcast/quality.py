"""Data quality checks for history and for each live snapshot.

Value checks look only at a reading and at earlier ones, never later ones, so cleaning a
backtest removes exactly what would have been removed live.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

from .schema import KEY, SCHEMA

# Physically plausible limits, inclusive, matched on the start of the series name (first match
# wins). Set wider than anything seen in 2024-2026, so a hit means a fault, not a rare day.
LIMITS = [
    ("carbon_", 1, 600),  # gCO2/kWh
    ("demand_forecast", 10_000, 70_000),  # MW, as are the next five
    ("wind_forecast", 0, 35_000),
    ("fuelhh_int", -4_000, 4_000),  # interconnectors export as well as import
    ("fuelinst_int", -4_000, 4_000),
    ("fuelhh_ps", -3_500, 3_500),  # pumped storage also consumes
    ("fuelinst_ps", -3_500, 3_500),
    ("fuel", 0, 45_000),
    ("wind_speed_100m", 0, 250),  # km/h
    ("shortwave_radiation", 0, 1_200),  # W/m2
    ("temperature_2m", -30, 45),  # C
]

# When Elexon's feed fails, every fuel reads zero, and the half-hours either side average real
# readings with zeros. Those look plausible one fuel at a time, so the check uses the total.
# Losing only one five-minute reading in six leaves every fuel at 83%. Unrelated power stations
# do not all fall together, so that is caught by requiring a drop in each of the main fuels.
OUTAGE_RATIO = 0.75
MAIN_FUELS = ("nuclear", "biomass", "wind", "ccgt")
MAIN_FUEL_RATIO = 0.9
OUTAGE_MEMORY = timedelta(hours=3)  # after this long, accept the lower level as real

# How old each live feed may be when a snapshot is saved: series prefix, time measured, hours.
# `known_at` is when a forecast was issued; `valid_at` is the newest period that was measured.
FRESHNESS = [
    ("carbon_actual", "valid_at", 3),
    ("fuelinst_", "valid_at", 1),
    ("wind_forecast", "known_at", 6),  # issued every 3-5 hours
    ("demand_forecast", "known_at", 2),
    ("wind_speed_100m", "known_at", 1),
]

HALF_HOURLY = ["carbon_actual", "fuelhh_ccgt", "fuelhh_nuclear", "fuelhh_wind"]
ROW = [*KEY, "known_at"]
FINDING = SCHEMA | {"check": pl.String, "detail": pl.String}


def out_of_range(data: pl.DataFrame) -> pl.DataFrame:
    low = high = pl.lit(None, dtype=pl.Float64)
    for prefix, lower, upper in reversed(LIMITS):
        match = pl.col("series").str.starts_with(prefix)
        low = pl.when(match).then(pl.lit(float(lower))).otherwise(low)
        high = pl.when(match).then(pl.lit(float(upper))).otherwise(high)
    return (
        data.with_columns(low=low, high=high)
        .filter(~pl.col("value").is_between("low", "high"))
        .with_columns(
            check=pl.lit("range"),
            detail=pl.format("outside {} to {}", "low", "high"),
        )
        .select(list(FINDING))
    )


def feed_outages(data: pl.DataFrame) -> pl.DataFrame:
    """Flag every fuel in periods where generation collapses against the last good one."""
    found = [pl.DataFrame(schema=FINDING)]
    for dataset in ("fuelhh", "fuelinst"):
        fuels = data.filter(pl.col("series").str.starts_with(dataset + "_"))
        steady = ~pl.col("series").str.contains("_int|_ps$")
        totals = (
            fuels.filter(steady)
            .unique(ROW)
            .group_by("valid_at", "known_at")
            .agg(
                pl.col("value").sum(),
                *[
                    pl.col("value")
                    .filter(pl.col("series") == f"{dataset}_{fuel}")
                    .sum()
                    .alias(fuel)
                    for fuel in MAIN_FUELS
                ],
            )
            .sort("valid_at", "known_at")
        )
        good_at, good, good_fuels = None, 0.0, ()
        bad = []
        for valid_at, known_at, total, *fuel in totals.iter_rows():
            recent = good_at is not None and valid_at - good_at <= OUTAGE_MEMORY
            collapsed = recent and total < OUTAGE_RATIO * good
            together = recent and all(
                now < MAIN_FUEL_RATIO * before for now, before in zip(fuel, good_fuels, strict=True)
            )
            if total <= 0 or collapsed or together:
                share = f"{total / good:.0%} of the last good total" if good else "no generation"
                bad.append((valid_at, known_at, share))
            else:
                good_at, good, good_fuels = valid_at, total, fuel
        times = {"valid_at": SCHEMA["valid_at"], "known_at": SCHEMA["known_at"]}
        periods = pl.DataFrame(bad, schema=times | {"detail": pl.String}, orient="row")
        found.append(
            fuels.join(periods, on=["valid_at", "known_at"])
            .with_columns(check=pl.lit("feed outage"))
            .select(list(FINDING))
        )
    return pl.concat(found)


def bad_values(data: pl.DataFrame) -> pl.DataFrame:
    """Every reading that should not be used, with the reason."""
    return pl.concat([out_of_range(data), feed_outages(data)]).sort("valid_at", "series")


def clean(data: pl.DataFrame) -> pl.DataFrame:
    """Drop bad readings. They become gaps; nothing is filled in."""
    return data.join(bad_values(data), on=ROW, how="anti")


def missing(data: pl.DataFrame, start: datetime, end: datetime) -> pl.DataFrame:
    """Half-hours in [start, end) with no reading, for series that should be complete."""
    grid = pl.datetime_range(start, end, "30m", closed="left", eager=True).alias("valid_at")
    expected = pl.DataFrame({"series": HALF_HOURLY}).join(
        grid.cast(SCHEMA["valid_at"]).to_frame(), how="cross"
    )
    return expected.join(data, on=["series", "valid_at"], how="anti").sort("series", "valid_at")


@dataclass(frozen=True)
class Issue:
    fatal: bool  # fatal: the operator's forecast, which cannot be recovered later, was not saved
    message: str


def check_live(data: pl.DataFrame, now: datetime) -> list[Issue]:
    """Check recent snapshots: is each source fresh and complete, and are its values sane?"""
    issues = []

    def series(name: str) -> pl.DataFrame:
        return data.filter(pl.col("series").str.starts_with(name))

    forecast = series("carbon_forecast")
    snapshots = forecast["known_at"].unique().sort()
    if snapshots.is_empty() or now - snapshots[-1] > timedelta(hours=1):
        issues.append(Issue(True, "carbon_forecast: not saved in the last hour"))
    else:
        latest = forecast.filter(pl.col("known_at") == snapshots[-1])
        reach = (latest["valid_at"].max() - snapshots[-1]) / timedelta(hours=1)
        # NESO sometimes stops extending its forecast. All that it published was still saved.
        if latest.height < 90 or reach < 46:
            issues.append(
                Issue(False, f"carbon_forecast: only {latest.height} periods, {reach:.0f}h ahead")
            )
        if len(snapshots) > 1 and (gap := snapshots[-1] - snapshots[-2]) > timedelta(hours=2.5):
            hours = gap / timedelta(hours=1)
            issues.append(Issue(False, f"logging gap: {hours:.1f}h since the previous snapshot"))

    for name, column, limit in FRESHNESS:
        newest = series(name)[column].max()
        if newest is None:
            issues.append(Issue(False, f"{name}: no data"))
        elif now - newest > timedelta(hours=limit):
            hours = (now - newest) / timedelta(hours=1)
            issues.append(Issue(False, f"{name}: {hours:.1f}h old (limit {limit}h)"))

    bad = bad_values(data)
    counts = bad.group_by("check", "series").agg(pl.len(), pl.col("value").last())
    for check, name, count, value in counts.sort("check", "series").iter_rows():
        issues.append(Issue(False, f"{name}: {count} bad readings ({check}, e.g. {value:g})"))
    return issues
