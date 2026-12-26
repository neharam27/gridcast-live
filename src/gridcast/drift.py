"""An alarm for forecasts that keep running too high or too low.

Each day gets one number: the average error (forecast minus outcome), giving the same weight to
every block of hours ahead. Single days are often off, so the alarm looks for errors that lean
the same way day after day. Two kinds are compared:

- `window`: the plain average over the last few days.
- `cusum`: a running total of errors beyond an allowance (Page, 1954), which never falls below
  zero. One total is kept for forecasts that are too high, and one for too low.

An alarm starts when its signal reaches a limit and ends once the signal is under half of it.

Rules set before seeing any result:

1. Every alarm gets the limit that gives one false alarm a year. That is measured on simulated
   years without drift: weeks drawn at random from 2025, with each month's average error removed.
2. The alarm that notices a lean of 10 gCO2/kWh soonest, on average, is used. That is tested on
   the same simulated years.
3. It is shown on the live page whatever the backtest says, as it changes no forecast.
4. Correcting forecasts by their recent average error is tested too, always or only during an
   alarm. The version with the lowest error in 2025 is put on live trial only if it clearly cuts
   the error from January to June 2026 (the 95% interval for the cut is above zero).

That forecasts ran about 12 too low in June 2026, and had drifted in November 2025, was already
known. The size in rule 2 was chosen with that in mind.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from .backtest import BUCKET_HOURS, HOLDOUT, weekly_gain
from .features import STEPS
from .variants import CONFIRM

SETUP = Path("models/drift.json")
BLOCKS = STEPS // (2 * BUCKET_HOURS)
ENOUGH = 12  # half-hours needed in every block of hours ahead before a day counts
ALARMS = {
    "average of 7 days": ("window", 7),
    "average of 14 days": ("window", 14),
    "average of 28 days": ("window", 28),
    "running total, allowance 2.5": ("cusum", 2.5),
    "running total, allowance 5": ("cusum", 5),
}
LEANS = (5, 10, 20)
TARGET_LEAN = 10
YEARS, SETTLE, YEAR = 1000, 60, 365  # simulated years, each after some days to settle in
PUBLISHED = timedelta(hours=3)  # after a day ends, wait this long for its last readings
LONGEST = 90  # days after which an unnoticed lean counts as this late
FIXES = {
    f"{when}, {days} days, {share:.0%}": (when, days, share)
    for when in ("always", "alarm only")
    for days in (7, 14, 28)
    for share in (0.5, 1.0)
}


def daily(rows: pl.DataFrame) -> pl.DataFrame:
    """The average error of each day that has enough outcomes at every distance ahead.

    `rows` needs `valid_at`, `block` (0 to 7) and `error`. A column `known` is optional: it says
    when each outcome was published, and the day is known once its last one is.
    """
    extra = [pl.col("known").max()] if "known" in rows.columns else []
    blocks = rows.group_by(pl.col("valid_at").dt.truncate("1d").alias("day"), "block").agg(
        pl.col("error").mean(), *extra, count=pl.col("valid_at").n_unique()
    )
    return (
        blocks.filter(pl.col("count") >= ENOUGH)
        .group_by("day")
        .agg(pl.col("error").mean(), *extra, blocks=pl.len())
        .filter(pl.col("blocks") == BLOCKS)
        .drop("blocks")
        .sort("day")
    )


def watch(errors: np.ndarray, kind: str, size: float, limit: float) -> np.ndarray:
    """The alarm after each day: 1 for too high, -1 for too low, 0 for none.

    `errors` has one row per series and one column per day.
    """
    # One row per day, so that each day's values sit together in memory. That is much faster.
    errors = np.ascontiguousarray(np.atleast_2d(errors).T)
    days, count = errors.shape
    state = np.zeros((days, count), dtype=np.int8)
    ringing = np.zeros((2, count), dtype=bool)
    total = np.zeros((2, count))
    sums = np.concatenate([np.zeros((1, count)), np.cumsum(errors, axis=0)])
    for day in range(days):
        if kind == "cusum":
            lean = np.stack([errors[day], -errors[day]])
            # Without a cap, a long drift would keep the alarm on long after it had ended.
            total = np.clip(total + lean - size, 0, limit)
            signal = total
        elif day + 1 < size:
            continue
        else:
            mean = (sums[day + 1] - sums[day + 1 - int(size)]) / size
            signal = np.stack([mean, -mean])
        ringing = (signal >= limit) | (ringing & (signal >= limit / 2))
        high = ringing[0] & (~ringing[1] | (signal[0] >= signal[1]))
        state[day] = np.where(high, 1, np.where(ringing[1], -1, 0))
    return state.T


def starts(state: np.ndarray) -> np.ndarray:
    """Where an alarm begins or changes direction."""
    before = np.concatenate([np.zeros((len(state), 1), dtype=state.dtype), state[:, :-1]], axis=1)
    return (state != 0) & (state != before)


def calm_years(days: pl.DataFrame, seed: int = 7) -> np.ndarray:
    """Simulated years without drift, made of real weeks with each month's average removed."""
    centred = days.sort("day").select(
        pl.col("error") - pl.col("error").mean().over(pl.col("day").dt.truncate("1mo"))
    )
    errors = centred.to_series().to_numpy()
    weeks = (SETTLE + YEAR) // 7 + 1
    first = np.random.default_rng(seed).integers(0, len(errors) - 6, (YEARS, weeks))
    return errors[first[:, :, None] + np.arange(7)].reshape(YEARS, -1)[:, : SETTLE + YEAR]


def false_alarms(years: np.ndarray, kind: str, size: float, limit: float) -> float:
    return float(starts(watch(years, kind, size, limit))[:, SETTLE:].sum(axis=1).mean())


def find_limit(years: np.ndarray, kind: str, size: float) -> float:
    """The limit that gives one false alarm a year."""
    low, high = 0.5, 200.0
    for _ in range(20):
        middle = (low + high) / 2
        if false_alarms(years, kind, size, middle) > 1:
            low = middle
        else:
            high = middle
    return round(high, 2)


def delays(years: np.ndarray, kind: str, size: float, limit: float, lean: float) -> np.ndarray:
    """Days until a lean that starts after SETTLE days is noticed, up to LONGEST."""
    shifted = years[:, : SETTLE + LONGEST].copy()
    shifted[:, SETTLE:] += lean
    noticed = watch(shifted, kind, size, limit)[:, SETTLE:] == 1
    return np.where(noticed.any(axis=1), noticed.argmax(axis=1) + 1, LONGEST)


def tune(days: pl.DataFrame) -> pl.DataFrame:
    """Each alarm's limit, and how fast it notices leans of different sizes."""
    years = calm_years(days)
    rows = []
    for name, (kind, size) in ALARMS.items():
        limit = find_limit(years, kind, size)
        row = {"alarm": name, "limit": limit, "false": false_alarms(years, kind, size, limit)}
        for lean in LEANS:
            row[f"delay_{lean}"] = float(delays(years, kind, size, limit, lean).mean())
        rows.append(row)
    return pl.DataFrame(rows).sort(f"delay_{TARGET_LEAN}", "alarm")


def errors_of(points: pl.DataFrame, known: pl.DataFrame) -> pl.DataFrame:
    """Backtest errors with the time each outcome was published. Stops before the locked period."""
    if points["origin"].max() >= HOLDOUT:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")
    return (
        points.join(known, on=["origin", "step"])
        .filter(
            pl.col("target").is_not_null(),
            pl.col("point").is_not_nan(),
            pl.col("valid_at") < HOLDOUT,
        )
        .select(
            "origin",
            "step",
            "valid_at",
            "target",
            "point",
            known="target_known_at",
            block=pl.col("step") // (2 * BUCKET_HOURS),
            error=pl.col("point") - pl.col("target"),
        )
    )


def at_issue(rows: pl.DataFrame, days: pl.DataFrame, state: np.ndarray) -> pl.DataFrame:
    """Add the alarm and the recent average errors, as known when each forecast was issued."""
    recent = days.with_columns(
        pl.col("known").cum_max(),
        alarm=pl.Series(state),
        **{f"mean_{n}": pl.col("error").rolling_mean(n) for n in (7, 14, 28)},
    ).drop("day", "error")
    return (
        rows.drop("known")
        .sort("origin")
        .join_asof(recent.sort("known"), left_on="origin", right_on="known")
        .with_columns(pl.col("alarm").fill_null(0), pl.col("^mean_.*$").fill_null(0))
    )


def fixed_points(rows: pl.DataFrame) -> pl.DataFrame:
    """Forecasts after each kind of correction."""
    columns = {}
    for name, (when, days, share) in FIXES.items():
        use = pl.lit(True) if when == "always" else pl.col("alarm") != 0
        lean = pl.when(use).then(share * pl.col(f"mean_{days}")).otherwise(0)
        columns[name] = (pl.col("point") - lean).clip(0)
    return rows.with_columns(**columns)


def gain(rows: pl.DataFrame, name: str) -> tuple[float, float, float]:
    """Percentage cut in mean absolute error from a correction, with a 95% interval."""
    ours, before = ((pl.col(c) - pl.col("target")).abs() for c in (name, "point"))
    return weekly_gain(rows, ours, before)


def decide(rows: pl.DataFrame) -> tuple[str, bool, tuple[float, float, float]]:
    """The chosen correction, whether it goes on trial, and its gain in 2026."""
    early = rows.filter(pl.col("origin") < CONFIRM)
    loss = early.select((pl.col(n) - pl.col("target")).abs().mean() for n in FIXES).row(0)
    chosen = min(zip(loss, FIXES, strict=True))[1]
    result = gain(rows.filter(pl.col("origin") >= CONFIRM), chosen)
    return chosen, result[1] > 0, result


def episodes(days: pl.DataFrame, state: np.ndarray) -> pl.DataFrame:
    """Each alarm: when it was on, its direction, and the average error meanwhile."""
    return (
        days.with_columns(alarm=pl.Series(state))
        .with_columns(run=pl.col("alarm").rle_id())
        .filter(pl.col("alarm") != 0)
        .group_by("run")
        .agg(
            pl.col("alarm").first(),
            pl.col("error").mean(),
            start=pl.col("day").min(),
            end=pl.col("day").max(),
            days=pl.len(),
        )
        .sort("start")
    )


def run(points: pl.DataFrame, known: pl.DataFrame) -> dict:
    """Tune the alarms on 2025, then apply the best one to the whole backtest."""
    rows = errors_of(points, known)
    days = daily(rows)
    alarms = tune(days.filter(pl.col("day") < CONFIRM))
    name, limit = alarms["alarm"][0], alarms["limit"][0]
    kind, size = ALARMS[name]
    state = watch(days["error"].to_numpy(), kind, size, limit)[0]
    return {
        "alarms": alarms,
        "setup": {"name": name, "kind": kind, "size": size, "limit": limit},
        "episodes": episodes(days, state),
        "days": days.height,
        "rows": fixed_points(at_issue(rows, days, state)),
    }


def report(result: dict, ranges: pl.DataFrame) -> str:
    """The results as Markdown. `ranges` holds the 80% range of every forecast."""
    alarms, rows = result["alarms"], result["rows"]
    lines = [
        "Errors in gCO2/kWh, as forecast minus outcome. Alarms are tuned on 2025.",
        "",
        "## Choosing the alarm",
        "",
        "Every limit gives one false alarm a year. Days until a lean that starts suddenly is "
        f"noticed, on average over {YEARS:,} simulated years (at most {LONGEST}):",
        "",
        "| Alarm | Limit | " + " | ".join(f"Lean of {lean}" for lean in LEANS) + " |",
        "|---|---:|" + "---:|" * len(LEANS),
    ]
    for row in alarms.iter_rows(named=True):
        waits = " | ".join(f"{row[f'delay_{lean}']:.1f}" for lean in LEANS)
        lines.append(f"| {row['alarm']} | {row['limit']:.1f} | {waits} |")
    found = result["episodes"]
    lines += [
        "",
        f"## Alarms from January 2025 to June 2026: {result['setup']['name']}",
        "",
        f"The alarm was on for {found['days'].sum()} of {result['days']} days.",
        "",
        "| First day | Last day | Days | Forecasts were | Average error |",
        "|---|---|---:|---|---:|",
    ]
    for row in found.iter_rows(named=True):
        side = "too high" if row["alarm"] > 0 else "too low"
        lines.append(
            f"| {row['start']:%Y-%m-%d} | {row['end']:%Y-%m-%d} | {row['days']} | {side} "
            f"| {row['error']:+.1f} |"
        )
    held = pl.col("target").is_between(pl.col("low"), pl.col("high"))
    groups = (
        rows.join(ranges.select("origin", "step", "low", "high"), on=["origin", "step"], how="left")
        .with_columns(error=pl.col("point") - pl.col("target"))
        .group_by("alarm")
        .agg(
            pl.len(),
            bias=pl.col("error").mean(),
            mae=pl.col("error").abs().mean(),
            held=held.mean(),
        )
        .sort("alarm")
    )
    lines += [
        "",
        "Forecasts by the alarm at the moment they were issued. These errors came afterwards. "
        "Ranges are scored from April 2025:",
        "",
        "| Alarm when issued | Average error | Size of error | 80% range held | Forecasts |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {-1: "Too low", 0: "None", 1: "Too high"}
    for row in groups.iter_rows(named=True):
        share = "-" if row["held"] is None else f"{row['held']:.0%}"
        lines.append(
            f"| {labels[row['alarm']]} | {row['bias']:+.1f} | {row['mae']:.1f} | {share} "
            f"| {row['len']:,} |"
        )
    chosen, trial, middle = decide(rows)
    lines += [
        "",
        "## Correcting forecasts by their recent average error",
        "",
        "Mean absolute error. The percentage is how much of the average error is removed.",
        "",
        "| Correction | 2025 | Jan-Jun 2026 |",
        "|---|---:|---:|",
    ]
    early = pl.col("origin") < CONFIRM
    for name in ("point", *FIXES):
        size = (pl.col(name) - pl.col("target")).abs()
        before, after = rows.select(a=size.filter(early).mean(), b=size.filter(~early).mean()).row(
            0
        )
        label = "none" if name == "point" else name
        lines.append(f"| {label} | {before:.2f} | {after:.2f} |")
    lines += [
        "",
        f"Lowest error in 2025: {chosen}. From January to June 2026 it cut the error by "
        f"{middle[0]:.1f}% ({middle[1]:.1f} to {middle[2]:.1f}), so it "
        + ("goes on live trial." if trial else "is not used."),
    ]
    return "\n".join(lines) + "\n"


def save_setup(setup: dict, path: Path = SETUP) -> None:
    path.write_text(json.dumps(setup) + "\n", encoding="utf-8", newline="\n")


def load_setup(path: Path = SETUP) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def live(rows: pl.DataFrame, setup: dict, now: datetime) -> dict | None:
    """The alarm for the live forecasts. `rows` are the scored pairs from `scoreboard`.

    It is worked out again each time, from forecasts of the newest model only. A new model starts
    afresh, as errors of the one it replaced say nothing about it.
    """
    if rows.is_empty():
        return None
    model = rows.sort("issued_at")["model"][-1]
    rows = rows.filter(pl.col("model") == model)
    since = rows["issued_at"].min()
    # Forecasts must first reach a day from every distance ahead, up to 48 hours.
    first = (since + timedelta(hours=48)).replace(hour=0, minute=0, second=0, microsecond=0)
    days = daily(
        rows.filter(
            pl.col("valid_at").dt.truncate("1d") + timedelta(days=1) + PUBLISHED <= now
        ).select(
            "valid_at",
            block=pl.col("hours_ahead") // BUCKET_HOURS,
            error=pl.col("forecast") - pl.col("actual"),
        )
    )
    state = np.zeros(0, dtype=np.int8)
    if days.height:
        errors = days["error"].to_numpy()
        state = watch(errors, setup["kind"], setup["size"], setup["limit"])[0]
    return {
        "model": model,
        "since": since,
        "ready": first + timedelta(days=1) + PUBLISHED,
        "alarm": int(state[-1]) if len(state) else None,
        "days": days.with_columns(alarm=pl.Series(state, dtype=pl.Int8)).to_dicts(),
    }


def live_report(result: dict | None) -> str:
    if result is None:
        return "Drift cannot be checked yet."
    if result["alarm"] is None:
        return f"Drift check for {result['model']} starts at {result['ready']:%Y-%m-%d %H:%M} UTC."
    count, state = len(result["days"]), result["alarm"]
    words = {
        0: "no drift found",
        1: "forecasts are running too high",
        -1: "forecasts are running too low",
    }
    average = np.mean([day["error"] for day in result["days"][-7:]])
    return (
        f"Drift check for {result['model']} over {count} full days: {words[state]}. "
        f"Average error of the last {min(count, 7)}: {average:+.1f}."
    )
