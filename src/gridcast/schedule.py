"""When to charge an electric car, and how much carbon a forecast saves by choosing the hours.

A car is plugged in at one time, must be ready by another and needs a number of hours of charging.
The plan picks the half-hours with the lowest forecast in between. Plans are compared on the
measured carbon intensity of the hours they picked:

- `right away`: charge from the moment the car is plugged in.
- `timer`: the hours that were cleanest on average in all earlier months. No forecast is needed, so
  this is what a forecast has to beat.
- `GridCast`: the lowest hours in the trained hybrid's forecast. `GridCast, one block` is for cars
  that cannot stop and start.
- `combination`: the same with the weighted combination of the hybrid and Chronos-3.
- `best possible`: the hours that turned out cleanest, known only afterwards.

Rules set before seeing any result:

1. The main case is a car plugged in at 18:00 and needed at 07:00, UK time, needing 4 hours of
   charging. The other cases show how the answer depends on the habit, and are reported
   whatever they say.
2. The forecast is said to beat the timer only if the 95% interval for the cut in carbon in the main
   case, resampling whole weeks, is above zero. The live page repeats that verdict.
3. Each plan uses the newest forecast issued by the time the car is plugged in. A night with any
   missing reading is left out for every plan.
4. The scheduler on the live page uses the headline forecast, whichever model does best here.

Carbon intensity here is the average over all generation. Extra demand is often met by gas, so
moving a charge can change real emissions by more or less than these figures say.
"""

import json
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from .backtest import HOLDOUT, weekly_gain
from .combine import KNOWN_AFTER

UK = ZoneInfo("Europe/London")
UTC = ZoneInfo("UTC")
HALF = timedelta(minutes=30)
OLDEST = timedelta(hours=3)  # a live plan needs a forecast this fresh
POWER = 7  # kW, a usual home charger
SETUP = Path("models/schedule.json")
# Plugged in, ready by (hours and minutes later on the clock), hours of charging.
CASES = {
    "overnight, 4 hours": (time(18), 1, time(7), 4),
    "overnight, 8 hours": (time(18), 1, time(7), 8),
    "daytime, 4 hours": (time(8), 0, time(18), 4),
    "a day and a half, 4 hours": (time(18), 2, time(6), 4),
}
MAIN = "overnight, 4 hours"
FORECASTS = {"GridCast": "hybrid", "combination": "weighted"}
PLANS = ["right away", "timer", "GridCast, one block", *FORECASTS, "best possible"]


def choose(values: np.ndarray, count: int, block: bool = False) -> np.ndarray:
    """Positions of the `count` lowest values, or of the lowest run of `count`. Ties go early."""
    values = np.asarray(values, dtype=float)
    if not 0 < count <= len(values):
        raise ValueError(f"Cannot choose {count} of {len(values)} half-hours")
    if block:
        sums = np.convolve(values, np.ones(count), mode="valid")
        first = int(np.argmin(np.round(sums, 6)))
        return np.arange(first, first + count)
    return np.sort(np.argsort(values, kind="stable")[:count])


def window(day: datetime, case: tuple) -> list[datetime]:
    """Every half-hour, in UTC, between plugging in on `day` and the time the car is needed."""
    plugged, days, ready, _ = case
    start = datetime.combine(day, plugged, UK).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=days), ready, UK).astimezone(UTC)
    return [start + i * HALF for i in range(int((end - start) / HALF))]


def slot(moment: datetime) -> int:
    """Half-hour of the day on UK clocks, 0 to 47."""
    local = moment.astimezone(UK)
    return 2 * local.hour + local.minute // 30


def profile(readings: dict[datetime, float]) -> np.ndarray:
    """The average reading in each half-hour of the UK day."""
    values = [[] for _ in range(48)]
    for moment, value in readings.items():
        values[slot(moment)].append(value)
    return np.array([np.mean(v) for v in values])


def carbon(
    times: list[datetime],
    count: int,
    actual: dict[datetime, float],
    usual: np.ndarray,
    forecasts: dict[str, dict[datetime, float]],
) -> dict[str, float] | None:
    """Average measured intensity of the hours each plan picks. None if anything is missing."""
    if any(actual.get(t) is None for t in times):
        return None
    if any(f.get(t) is None for f in forecasts.values() for t in times):
        return None
    measured = np.array([actual[t] for t in times])
    picks = {
        "right away": np.arange(count),
        "timer": choose(np.array([usual[slot(t)] for t in times]), count),
        "best possible": choose(measured, count),
    }
    for name, forecast in forecasts.items():
        values = np.array([forecast[t] for t in times])
        picks[name] = choose(values, count)
        if name == "GridCast":
            picks[f"{name}, one block"] = choose(values, count, block=True)
    return {name: float(measured[hours].mean()) for name, hours in picks.items()}


def run(points: pl.DataFrame, readings: pl.DataFrame, limit: datetime = HOLDOUT) -> pl.DataFrame:
    """The carbon of every plan for each case and day of the backtest.

    `points` has `origin`, `valid_at` and one column per model. `readings` has `valid_at` and
    `target`, and may begin earlier, as the timer learns from every month before the one it is in.
    """
    if points["origin"].max() >= limit:
        raise ValueError(f"The period from {HOLDOUT:%Y-%m-%d} is reserved for the final test")
    readings = readings.filter(pl.col("valid_at") < limit, pl.col("target").is_not_null())
    actual = dict(readings.unique("valid_at").select("valid_at", "target").iter_rows())
    issued = {
        origin: {
            name: dict(zip(part["valid_at"], part[c], strict=True)) for name, c in FORECASTS.items()
        }
        for (origin,), part in points.group_by("origin")
    }
    origins = sorted(issued)
    rows, usual, month = [], None, None
    day = origins[0].date()
    while day <= origins[-1].date():
        for name, case in CASES.items():
            times = window(day, case)
            made = [o for o in (times[0] - i * HALF for i in range(12)) if o in issued]
            if not made:
                continue
            if (day.year, day.month) != month:
                month = (day.year, day.month)
                begin = datetime(day.year, day.month, 1, tzinfo=UTC)
                usual = profile({t: v for t, v in actual.items() if t + KNOWN_AFTER <= begin})
            result = carbon(times, 2 * case[3], actual, usual, issued[made[0]])
            if result:
                rows.append({"case": name, "origin": times[0], **result})
        day += timedelta(days=1)
    return pl.DataFrame(rows)


def gain(rows: pl.DataFrame, plan: str, reference: str) -> tuple[float, float, float]:
    """Percentage cut in carbon, with a 95% interval."""
    return weekly_gain(rows, pl.col(plan), pl.col(reference))


def setup(rows: pl.DataFrame, readings: pl.DataFrame) -> dict:
    """What the live page needs: the timer, and the verdict of the main case."""
    past = readings.filter(pl.col("valid_at") < HOLDOUT, pl.col("target").is_not_null())
    usual = profile(dict(past.unique("valid_at").select("valid_at", "target").iter_rows()))
    cases = []
    for name in CASES:
        part = rows.filter(pl.col("case") == name)
        cuts = {
            "against_right_away": ("GridCast", "right away"),
            "against_timer": ("GridCast", "timer"),
            "timer_against_right_away": ("timer", "right away"),
            "best_against_right_away": ("best possible", "right away"),
        }
        cases.append(
            {"name": name, "days": part.height}
            | {key: [round(v, 1) for v in gain(part, *pair)] for key, pair in cuts.items()}
        )
    return {"profile": usual.round(2).tolist(), "cases": cases}


def live(
    forecasts: pl.DataFrame, neso: pl.DataFrame, actual: pl.DataFrame, usual: list, now: datetime
) -> dict | None:
    """The main case, night by night, using forecasts issued before the car was plugged in.

    NESO's forecast is the one saved in the same snapshot. The timer is the one learned before the
    locked period, and does not change. `actual` has one frozen reading per half-hour.
    """
    issued = forecasts["issued_at"].unique().sort().to_list()
    if not issued:
        return None
    theirs = neso.filter(pl.col("series") == "carbon_forecast")
    measured = dict(actual.select("valid_at", "actual").iter_rows())
    nights = []
    day = issued[0].astimezone(UK).date()
    while (times := window(day, CASES[MAIN]))[-1] + HALF <= now:
        made = [t for t in issued if times[0] - OLDEST <= t <= times[0]]
        if made:
            ours = forecasts.filter(pl.col("issued_at") == made[-1])
            other = theirs.filter(pl.col("known_at") == made[-1])
            plans = {
                "GridCast": dict(ours.select("valid_at", "forecast").iter_rows()),
                "NESO": dict(other.select("valid_at", "value").iter_rows()),
            }
            result = carbon(times, 2 * CASES[MAIN][3], measured, np.array(usual), plans)
            if result:
                nights.append({"night": times[0], "issued_at": made[-1], **result})
        day += timedelta(days=1)
    if not nights:
        return None
    names = [name for name in nights[0] if name not in ("night", "issued_at")]
    return {
        "nights": nights,
        "average": {name: float(np.mean([night[name] for night in nights])) for name in names},
    }


def live_report(result: dict | None) -> str:
    if result is None:
        return "No night of charging can be scored yet."
    shown = ", ".join(
        f"{name} {result['average'][name]:.1f}"
        for name in ("right away", "timer", "GridCast", "NESO", "best possible")
    )
    return f"Car charging over {len(result['nights'])} live nights, gCO2/kWh: {shown}."


def save_setup(content: dict, path: Path = SETUP) -> None:
    path.write_text(json.dumps(content) + "\n", encoding="utf-8", newline="\n")


def load_setup(path: Path = SETUP) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def report(rows: pl.DataFrame) -> str:
    """The results as Markdown, ending with the verdict the rules lead to."""

    def text(values: tuple[float, float, float]) -> str:
        return f"{values[0]:.1f}% ({values[1]:.1f} to {values[2]:.1f})"

    lines = [
        f"Charging an electric car, {rows['origin'].min():%Y-%m-%d} to "
        f"{rows['origin'].max():%Y-%m-%d}. Average carbon intensity of the hours used, in "
        "gCO2/kWh. Cuts are in total carbon, with 95% intervals.",
    ]
    for name in CASES:
        part = rows.filter(pl.col("case") == name)
        lines += [
            "",
            f"## {name[0].upper()}{name[1:]} ({part.height} days)",
            "",
            "| Plan | gCO2/kWh | Cut vs right away | Cut vs timer |",
            "|---|---:|---:|---:|",
        ]
        for plan in PLANS:
            cuts = [
                "-" if plan == other else text(gain(part, plan, other))
                for other in ("right away", "timer")
            ]
            lines.append(f"| {plan} | {part[plan].mean():.1f} | " + " | ".join(cuts) + " |")
        now, best, ours = (part[p].mean() for p in ("right away", "best possible", "GridCast"))
        share = f"{(now - ours) / (now - best):.0%}" if now > best else "none"
        better = (part["GridCast"] < part["timer"]).mean()
        worse = (part["GridCast"] > part["timer"]).mean()
        lines += [
            "",
            f"GridCast got {share} of the greatest possible cut. It was "
            f"cleaner than the timer on {better:.0%} of days and dirtier on {worse:.0%}.",
        ]
    main = rows.filter(pl.col("case") == MAIN)
    ours, timer = gain(main, "GridCast", "right away"), gain(main, "GridCast", "timer")
    kilos = POWER * CASES[MAIN][3] / 1000 * (main["right away"] - main["GridCast"]).mean()
    lines += [
        "",
        f"Main case: GridCast cut carbon by {text(ours)} against charging right away, or "
        f"{kilos:.2f} kg a night at {POWER} kW. Against the timer the cut was {text(timer)}, so it "
        + ("beats the timer." if timer[1] > 0 else "does not clearly beat the timer."),
    ]
    return "\n".join(lines) + "\n"
