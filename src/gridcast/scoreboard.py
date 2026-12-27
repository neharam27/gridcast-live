"""Score the live forecasts against what happened, side by side with NESO's.

The rules are explained in docs/live.md. They were committed before any live score was computed.
"""

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from . import quality, schedule, store
from .backtest import BUCKET_HOURS, weekly_gain
from .live import FORECAST
from .ranges import with_scores

PERIOD = timedelta(minutes=30)
FINAL_AFTER = timedelta(hours=48)  # NESO revises its readings for a day or two
WEEKS_NEEDED = 8  # before that, the page does not name a winner
LEVELS = (80, 95)
KEYS = ["issued_at", "valid_at"]
LOOK_BACK = (6, 24, 42)  # hours between a forecast and the half-hour it is shown for
LOOK_BACK_DAYS = 7


def outcomes(actual: pl.DataFrame) -> pl.DataFrame:
    """Each half-hour's reading: the last one seen up to FINAL_AFTER its end, then frozen."""
    return (
        quality.clean(actual)
        .filter(pl.col("collected_at") <= pl.col("valid_at") + PERIOD + FINAL_AFTER)
        .sort("collected_at")
        .group_by("valid_at")
        .agg(actual=pl.col("value").last())
    )


def pairs(forecasts: pl.DataFrame, neso: pl.DataFrame, now: datetime) -> pl.DataFrame:
    """One row per half-hour that both forecasts covered and that has a reading.

    NESO's forecast is the one saved in the same snapshot, so both had the same moment to work
    from. Only the first forecast in each clock hour counts, so an extra run adds no weight.
    """
    first = pl.col("issued_at") == pl.col("issued_at").min().over(
        pl.col("issued_at").dt.truncate("1h")
    )
    theirs = neso.filter(pl.col("series") == "carbon_forecast").select(
        "valid_at", issued_at="known_at", neso="value"
    )
    return (
        forecasts.filter(first)
        .join(theirs, on=KEYS)
        .join(outcomes(neso.filter(pl.col("series") == "carbon_actual")), on="valid_at")
        .with_columns(
            origin=pl.col("issued_at"),
            hours_ahead=(pl.col("valid_at") - pl.col("issued_at")).dt.total_hours()
            // BUCKET_HOURS
            * BUCKET_HOURS,
            final=pl.col("valid_at") + PERIOD + FINAL_AFTER <= now,
        )
        .sort(KEYS)
    )


def load(root: Path, now: datetime) -> pl.DataFrame:
    files = store.forecast_files(root)
    forecasts = pl.read_parquet(files) if files else pl.DataFrame(schema=FORECAST)
    neso = store.scan(root, "live", "neso").filter(
        pl.col("series").is_in(["carbon_forecast", "carbon_actual"])
    )
    return pairs(forecasts, neso.collect(), now)


def charging(root: Path, now: datetime) -> dict | None:
    """How well car charging plans made from the live forecasts turned out."""
    files = store.forecast_files(root)
    if not files:
        return None
    neso = store.scan(root, "live", "neso").filter(
        pl.col("series").is_in(["carbon_forecast", "carbon_actual"])
    )
    neso = neso.collect()
    readings = outcomes(neso.filter(pl.col("series") == "carbon_actual"))
    usual = schedule.load_setup()["profile"]
    return schedule.live(pl.read_parquet(files), neso, readings, usual, now)


def summary(rows: pl.DataFrame) -> dict | None:
    """Mean absolute errors, and how often the ranges held."""
    if rows.is_empty():
        return None
    ours, theirs = ((pl.col(c) - pl.col("actual")) for c in ("forecast", "neso"))
    measures = {
        "ours": ours.abs().mean(),
        "neso": theirs.abs().mean(),
        "ours_bias": ours.mean(),
        "neso_bias": theirs.mean(),
        "count": pl.len(),
    }
    for level in LEVELS:
        held = pl.col("actual").is_between(pl.col(f"low_{level}"), pl.col(f"high_{level}"))
        measures[f"held_{level}"] = held.mean()
    span = rows["issued_at"].max() - rows["issued_at"].min()
    result = {
        "all": rows.select(**measures).row(0, named=True),
        "leads": rows.group_by("hours_ahead").agg(**measures).sort("hours_ahead").to_dicts(),
        "forecasts": rows["issued_at"].n_unique(),
        "half_hours": rows["valid_at"].n_unique(),
        "final": rows["final"].mean(),
        "first": rows["issued_at"].min(),
        "last": rows["valid_at"].max(),
        "weeks_needed": WEEKS_NEEDED,
        "gain": None,
    }
    if span >= timedelta(weeks=WEEKS_NEEDED):
        result["gain"] = weekly_gain(rows, ours.abs(), theirs.abs())
    return result


def look_back(rows: pl.DataFrame, now: datetime) -> list[dict]:
    """What was forecast about 6, 24 and 42 hours before each recent half-hour, and what happened.

    Each half-hour uses the last scored forecast issued at least that long before it, or is left as
    a gap if there is none from the three hours before that.
    """
    results = []
    ahead = pl.col("valid_at") - pl.col("issued_at")
    recent = rows.filter(pl.col("valid_at") >= now - timedelta(days=LOOK_BACK_DAYS))
    for hours in LOOK_BACK:
        shown = (
            recent.filter(ahead >= timedelta(hours=hours), ahead < timedelta(hours=hours + 3))
            .sort("issued_at")
            .group_by("valid_at")
            .last()
            .sort("valid_at")
        )
        if shown.is_empty():
            continue
        ours, theirs = ((pl.col(c) - pl.col("actual")).abs().mean() for c in ("forecast", "neso"))
        columns = {
            "at": "valid_at",
            "actual": "actual",
            "ours": pl.col("forecast").round(1),
            "low": pl.col("low_80").round(1),
            "high": pl.col("high_80").round(1),
            "neso": "neso",
        }
        points = shown.select(**columns).upsample("at", every="30m")
        held = pl.col("actual").is_between("low_80", "high_80").mean()
        results.append(
            {
                "hours": hours,
                "points": points.to_dicts(),
                "count": shown.height,
                **shown.select(ours=ours, neso=theirs, held=held).row(0, named=True),
            }
        )
    return results


def challenge(rows: pl.DataFrame, root: Path, names: dict[str, str]) -> dict | None:
    """Score forecasts on trial, on exactly the rows that all of them and the main one cover.

    `names` maps each trial forecast's folder to its label.
    """
    models = {"GridCast": "forecast", "NESO": "neso"}
    held = {}
    for number, (name, label) in enumerate(names.items()):
        files = store.forecast_files(root, name)
        if not files:
            continue
        part = pl.read_parquet(files).select(
            *KEYS,
            pl.col("forecast", "low_80", "high_80").name.suffix(f"_{number}"),
        )
        rows = rows.join(part, on=KEYS)
        models[label] = f"forecast_{number}"
        held[label] = pl.col("actual").is_between(f"low_80_{number}", f"high_80_{number}")
    if not held or rows.is_empty():
        return None
    measures = {name: (pl.col(c) - pl.col("actual")).abs().mean() for name, c in models.items()}
    measures["count"] = pl.len()
    by_lead = rows.group_by("hours_ahead").agg(**measures).sort("hours_ahead")
    return {
        "models": list(models),
        "all": rows.select(**measures).row(0, named=True),
        "leads": by_lead.to_dicts(),
        "held_80": rows.select(**{name: test.mean() for name, test in held.items()}).to_dicts()[0],
        "forecasts": rows["issued_at"].n_unique(),
        "first": rows["issued_at"].min(),
    }


def challenge_report(result: dict | None) -> str:
    if result is None:
        return "No forecast on trial can be scored yet.\n"
    names = result["models"]
    lines = [
        f"On trial: {result['forecasts']} forecasts since {result['first']:%Y-%m-%d %H:%M} UTC, "
        "all scored on the same half-hours.",
        "",
        "| Hours ahead | " + " | ".join(names) + " | Pairs |",
        "|---|" + "---:|" * (len(names) + 1),
    ]
    blocks = [(f"{b['hours_ahead']}-{b['hours_ahead'] + BUCKET_HOURS}", b) for b in result["leads"]]
    for label, block in [*blocks, ("All", result["all"])]:
        errors = " | ".join(f"{block[name]:.1f}" for name in names)
        lines.append(f"| {label} | {errors} | {block['count']:,} |")
    held = ", ".join(f"{name} {share:.0%}" for name, share in result["held_80"].items())
    return "\n".join([*lines, "", f"80% ranges held: {held}."]) + "\n"


def ranges_trial(rows: pl.DataFrame, root: Path) -> dict | None:
    """Compare the usual ranges with the self-adjusting ones, on half-hours that both cover."""
    files = store.forecast_files(root, "adaptive-ranges")
    if not files:
        return None
    ends = [f"{end}_{level}" for level in LEVELS for end in ("low", "high")]
    trial = pl.read_parquet(files).select(*KEYS, pl.col(ends).name.suffix("_adjusted"))
    rows = rows.join(trial, on=KEYS)
    if rows.is_empty():
        return None
    levels = {}
    for level in LEVELS:
        levels[level] = {}
        for name, suffix in (("usual", ""), ("adjusted", "_adjusted")):
            low, high = f"low_{level}{suffix}", f"high_{level}{suffix}"
            part = rows.select(target="actual", low=low, high=high, level=pl.lit(level / 100))
            measures = with_scores(part).select(pl.col("held", "width", "score").mean())
            levels[level][name] = measures.row(0, named=True)
    return {
        "levels": levels,
        "forecasts": rows["issued_at"].n_unique(),
        "first": rows["issued_at"].min(),
        "count": rows.height,
    }


def ranges_report(result: dict | None) -> str:
    if result is None:
        return "The self-adjusting ranges cannot be scored yet.\n"
    lines = [
        f"Ranges on trial: {result['forecasts']} forecasts since {result['first']:%Y-%m-%d %H:%M} "
        f"UTC, {result['count']:,} pairs. Lower scores win.",
        "",
        "| Range | Ends | Held | Width | Interval score |",
        "|---|---|---:|---:|---:|",
    ]
    for level, methods in result["levels"].items():
        for name, m in methods.items():
            lines.append(
                f"| {level}% | {name} | {m['held']:.0%} | {m['width']:.1f} | {m['score']:.1f} |"
            )
    return "\n".join(lines) + "\n"


def report(result: dict | None) -> str:
    """The scores as Markdown."""
    if result is None:
        return "No live forecast can be scored yet.\n"
    lines = [
        f"{result['forecasts']} forecasts issued since {result['first']:%Y-%m-%d %H:%M} UTC, "
        f"covering {result['half_hours']} half-hours with a reading. "
        f"{result['final']:.0%} of readings are final.",
        "",
        "| Hours ahead | GridCast error | NESO error | 80% range held | 95% range held | Pairs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    blocks = [(f"{b['hours_ahead']}-{b['hours_ahead'] + BUCKET_HOURS}", b) for b in result["leads"]]
    for name, block in [*blocks, ("All", result["all"])]:
        lines.append(
            f"| {name} | {block['ours']:.1f} | {block['neso']:.1f} "
            f"| {block['held_80']:.0%} | {block['held_95']:.0%} | {block['count']:,} |"
        )
    if result["gain"] is None:
        lines += ["", f"Too early to name a winner: that needs {WEEKS_NEEDED} weeks of forecasts."]
    else:
        middle, low, high = result["gain"]
        verdict = f"{middle:.1f}% (95% interval {low:.1f} to {high:.1f}). Below zero favours NESO."
        lines += ["", f"Cut in error compared with NESO: {verdict}"]
    return "\n".join(lines) + "\n"
