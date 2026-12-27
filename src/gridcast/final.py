"""The one final test, on issue times from 1 July to 19 December 2026.

Every model, setting and rule was chosen on earlier data. No forecast for this period was scored
before the test. The period ends where the last 48-hour forecast still has readings for all of it.

Nothing here is new: each method is run as it was in the earlier backtests. Models are retrained
and weights and range sizes relearned at the start of each month, from outcomes known by then.
Chronos-3 small is not trained. NESO is absent, as it does not say when its past forecasts were
issued. The live scores compare with it.

Rules set before seeing any result:

1. The main question is whether the weighted combination of the hybrid and Chronos-3 small has a
   lower mean absolute error than the hybrid alone. The answer is yes only if the 95% interval for
   the cut, resampling whole weeks, is above zero.
2. The questions in `QUESTIONS` are answered in the same way. They are secondary: with several of
   them, one could pass by luck. An 80% range passes if it held 75% to 85% of the time.
3. Every answer is published, whatever it is, beside the figure found earlier.
4. The test is run once. If it stops because of a technical fault, it is continued with the same
   methods, and that is reported. A fault found afterwards is reported beside the first result,
   which stays.
5. No model or setting is changed because of the results. The locked period is then used up, and
   the live scores become the only untouched test.

The live models were trained on outcomes from this period, as they should be, but they are not
used here.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from . import adaptive, backtest, combine, foundation, ranges, schedule
from .backtest import HOLDOUT, improvement
from .challenger import NAME, REVISION
from .features import origins
from .models import MODELS

END = datetime(2026, 12, 20, tzinfo=UTC)
CHOSEN = ["same time", "linear", "lightgbm", "hybrid"]
KEYS = backtest.KEYS
HELD = (0.75, 0.85)
ADJUSTED = "aci 0.05"  # on live trial since 26 December
COMBINED = "combination, averaged ends"
DAY_AND_A_HALF = "a day and a half, 4 hours"
QUESTIONS = {
    "Does the combination beat the hybrid?": "main",
    "Does the combination beat Chronos-3 small?": "point",
    "Does the hybrid beat LightGBM alone?": "point",
    "Does the hybrid beat the same time on the latest known day?": "point",
    "Did the hybrid's 80% range hold 75% to 85% of the time?": "range",
    "Did the combination's 80% range hold 75% to 85% of the time?": "range",
    "Do self-adjusting ranges (0.05 a day) have a smaller weekly gap?": "range",
    "Charging overnight, 4 hours: does GridCast beat the timer?": "charging",
    "Charging within a day and a half: does GridCast beat the timer?": "charging",
}


def _once(path: Path, make) -> pl.DataFrame:
    """The saved table, or else a new one, saved in one step so that half a file never counts."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        make().write_parquet(part)
        os.replace(part, path)
    return pl.read_parquet(path)


def forecasts(
    table: pl.DataFrame, history: pl.DataFrame, folder: Path, start: datetime, end: datetime
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Forecasts from the project's models and from Chronos-3 for issue times in [start, end)."""
    models = {name: MODELS[name] for name in CHOSEN}
    ours = _once(
        folder / "models.parquet",
        lambda: backtest.run(table, models, start, end, use_holdout=True),
    )
    theirs = _once(
        folder / "chronos.parquet",
        lambda: foundation.run(
            foundation.load(f"amazon/{NAME}", revision=REVISION),
            history,
            origins(start, end),
            batch_size=64,
        ),
    )
    return ours, theirs


def evaluate(
    table: pl.DataFrame, ours: pl.DataFrame, theirs: pl.DataFrame, start: datetime, end: datetime
) -> dict[str, pl.DataFrame]:
    """Everything the report needs, for issue times in [start, end).

    `ours` and `theirs` also hold the earlier backtests, which weights and range sizes learn from.
    """
    ours, theirs = (part.filter(pl.col("origin") < end) for part in (ours, theirs))
    hybrid = ours.rename({"hybrid": "point"})
    fixed = ranges.run(table, hybrid, {"fixed": ranges.fixed}, limit=end)
    joined = combine.points(combine.join(ours, theirs, fixed, limit=end))
    spans = combine.spans(joined, "weighted").filter(
        pl.col("method").is_in(["hybrid", "chronos", COMBINED])
    )
    moving = adaptive.run(table, hybrid, {ADJUSTED: adaptive.RULES[ADJUSTED]}, limit=end)
    moving = moving.filter(pl.col("method").is_in([adaptive.REFERENCE, ADJUSTED]))
    readings = table.select("valid_at", "target")
    charging = schedule.run(joined, readings, limit=end)
    others = ours.select("origin", "step", *(n for n in CHOSEN if n != "hybrid"))
    points = joined.join(others, on=["origin", "step"], how="left", maintain_order="left").select(
        *KEYS, *CHOSEN, "chronos", combination="weighted"
    )
    results = {"points": points, "spans": spans, "moving": moving, "charging": charging}
    return {name: rows.filter(pl.col("origin") >= start) for name, rows in results.items()}


def answers(results: dict[str, pl.DataFrame]) -> list[dict]:
    """One row per question: the figure, its interval if it has one, and whether it passed."""
    points = results["points"]
    gaps, _ = adaptive.compare(results["moving"], ADJUSTED)

    def held(method: str) -> tuple[float, None, None]:
        rows = results["spans"].filter(pl.col("method") == method, pl.col("level") == 0.8)
        return ranges.score(rows)["coverage"][0], None, None

    def charge(case: str) -> tuple[float, float, float]:
        rows = results["charging"].filter(pl.col("case") == case)
        return schedule.gain(rows, "GridCast", "timer")

    figures = [
        improvement(points, "combination", "hybrid"),
        improvement(points, "combination", "chronos"),
        improvement(points, "hybrid", "lightgbm"),
        improvement(points, "hybrid", "same time"),
        held("hybrid"),
        held(COMBINED),
        gaps,
        charge(schedule.MAIN),
        charge(DAY_AND_A_HALF),
    ]
    rows = []
    for question, (value, low, high) in zip(QUESTIONS, figures, strict=True):
        passed = HELD[0] <= value <= HELD[1] if low is None else low > 0
        rows.append(
            {"question": question, "value": value, "low": low, "high": high, "passed": passed}
        )
    return rows


def _figure(row: dict) -> str:
    if row["low"] is None:
        return f"{row['value']:.1%}"
    return f"{row['value']:.1f}% ({row['low']:.1f} to {row['high']:.1f})"


def report(now: dict[str, pl.DataFrame], before: dict[str, pl.DataFrame]) -> str:
    """The results as Markdown, beside the same figures from the earlier backtest."""
    points, spans, charging = now["points"], now["spans"], now["charging"]
    lines = [
        "The rules in `src/gridcast/final.py` were committed before this was run. Figures are cuts "
        "in error, weekly gap or carbon with 95% intervals, or the share of the time a range held. "
        f"Earlier figures are for issue times until {before['points']['origin'].max():%Y-%m-%d}.",
        "",
        "| Question | Final test | Earlier | Answer |",
        "|---|---:|---:|---|",
    ]
    for row, old in zip(answers(now), answers(before), strict=True):
        name = row["question"]
        name = f"**{name}**" if QUESTIONS[name] == "main" else name
        answer = "yes" if row["passed"] else "no" if row["low"] is None else "not clearly"
        lines.append(f"| {name} | {_figure(row)} | {_figure(old)} | {answer} |")
    lines += ["", "## Forecasts", "", backtest.report(points, "hybrid").rstrip()]
    names = [n for n in points.columns if n not in KEYS]
    monthly = backtest.score(points, pl.col("origin").dt.strftime("%Y-%m"))
    monthly = monthly.pivot("model", index="group", values="mae").sort("group")
    lines += [
        "",
        "MAE by month:",
        "",
        "| Month | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
        *(
            f"| {row['group']} | " + " | ".join(f"{row[n]:.1f}" for n in names) + " |"
            for row in monthly.iter_rows(named=True)
        ),
        "",
        "## Ranges",
        "",
        "| Method | Range | Held | Width | Interval score |",
        "|---|---:|---:|---:|---:|",
    ]
    moving = now["moving"].filter(pl.col("method") == ADJUSTED)
    moving = moving.with_columns(method=pl.lit(f"hybrid, self-adjusting ({ADJUSTED})"))
    for part in (spans, moving):
        for row in ranges.score(part).sort("level", "score").iter_rows(named=True):
            lines.append(
                f"| {row['method']} | {row['level']:.0%} | {row['coverage']:.1%} "
                f"| {row['width']:.1f} | {row['score']:.1f} |"
            )
    lines += ["", schedule.report(charging).replace("\n## ", "\n### ").rstrip()]
    lines[-1] = "## Charging\n\n" + lines[-1]
    return "\n".join(lines) + "\n"


def run(root: Path, folder: Path, start: datetime = HOLDOUT, end: datetime = END) -> str:
    """Forecast, evaluate and describe issue times in [start, end)."""
    from . import store

    table = pl.read_parquet(root / "features.parquet")
    history = store.scan(root, "history").collect()
    ours, theirs = forecasts(table, history, folder, start, end)
    early = pl.col("origin") < start
    old_ours = pl.read_parquet(root / "backtest.parquet").filter(early).select(*KEYS, *CHOSEN)
    old_theirs = pl.read_parquet(root / "zeroshot" / f"{NAME}.parquet").filter(early)
    before = evaluate(table, old_ours, old_theirs, backtest.FIRST_TEST, start)
    now = evaluate(table, pl.concat([old_ours, ours]), pl.concat([old_theirs, theirs]), start, end)
    for name, rows in now.items():
        rows.write_parquet(folder / f"{name}.parquet")
    return report(now, before)
