"""Two pages: a dashboard with the forecast and its track record, and the state of the data.

Python works out the facts and the pages draw them. The pages are static, so they measure the age
of the last snapshot in the reader's browser. Otherwise a stopped collector would still look
healthy.
"""

import json
from datetime import datetime, timedelta
from importlib.resources import files
from itertools import pairwise
from pathlib import Path

import polars as pl

from . import quality, store
from .schema import as_of

DAYS = 7
CHALLENGER = "chronos-3-small"
TRIAL = {"chronos-3-small": "Chronos-3", "combination": "Combination"}
HOUR = timedelta(hours=1)
WINDOW_HOURS = 3
FEEDS = {
    "carbon_forecast": "NESO carbon forecast",
    "carbon_actual": "NESO measured carbon",
    "fuelinst_": "Elexon generation",
    "wind_forecast": "Elexon wind forecast",
    "demand_forecast": "Elexon demand forecast",
    "wind_speed_100m": "Open-Meteo weather",
}


def _hour(moment: datetime) -> datetime:
    return moment.replace(minute=0, second=0, microsecond=0)


def coverage(snapshots: list[datetime], now: datetime, started: datetime) -> list[dict]:
    """Was a snapshot saved in each hour? The current hour counts only once it has one."""
    saved = {_hour(moment) for moment in snapshots}
    hour = max(_hour(started), _hour(now) - timedelta(days=DAYS) + HOUR)
    hours = []
    while hour <= _hour(now):
        if hour in saved or hour < _hour(now):
            hours.append({"hour": hour, "saved": hour in saved})
        hour += HOUR
    return hours


def cleanest(issued: pl.DataFrame, now: datetime) -> dict | None:
    """The three hours in a row with the lowest and the highest forecast in the next 24 hours."""
    ahead = issued.filter(
        pl.col("valid_at") >= now, pl.col("valid_at") < now + timedelta(days=1)
    ).sort("valid_at")
    size = 2 * WINDOW_HOURS
    times, values = ahead["valid_at"].to_list(), ahead["forecast"].to_list()
    windows = [
        {"start": times[i], "end": times[i] + WINDOW_HOURS * HOUR, "value": sum(part) / size}
        for i in range(len(times) - size + 1)
        # A window must not span a missing half-hour.
        if times[i + size - 1] - times[i] == (size - 1) * HOUR / 2
        for part in [values[i : i + size]]
    ]
    if not windows:
        return None
    return {
        "lowest": min(windows, key=lambda w: w["value"]),
        "highest": max(windows, key=lambda w: w["value"]),
        "average": ahead["forecast"].mean(),
    }


def summarise(
    data: pl.DataFrame,
    now: datetime,
    started: datetime | None = None,
    issued: pl.DataFrame | None = None,
    issued_count: int = 0,
    scores: dict | None = None,
    challenger: pl.DataFrame | None = None,
    challenge: dict | None = None,
    ranges_trial: dict | None = None,
    drift: dict | None = None,
    look_back: list[dict] | None = None,
    charging: dict | None = None,
) -> dict:
    """Everything the pages show.

    `started` is the first snapshot ever saved, and `issued` is this project's newest forecast.
    `challenger` is the newest forecast of the pretrained model on trial. `scores`, `challenge`,
    `ranges_trial`, `look_back` and `charging["live"]` come from `scoreboard`, and `drift` from
    the module of that name.
    """

    def series(name: str) -> pl.DataFrame:
        return data.filter(pl.col("series").str.starts_with(name))

    forecast = series("carbon_forecast")
    snapshots = forecast["known_at"].unique().sort().to_list()
    started = started or (snapshots[0] if snapshots else now)

    feeds = []
    for name, column, limit in [("carbon_forecast", "known_at", 1), *quality.FRESHNESS]:
        newest = series(name)[column].max()
        age = None if newest is None else (now - newest) / HOUR
        feeds.append(
            {
                "name": FEEDS[name],
                "newest": newest,
                "age": age,
                "limit": limit,
                "ok": age is not None and age <= limit,
            }
        )

    day = data.filter(pl.col("collected_at") >= now - timedelta(days=1))
    actual = as_of(quality.clean(series("carbon_actual")), now)
    values = dict(actual.select("valid_at", "value").iter_rows())
    half = timedelta(minutes=30)
    # The last 24 hours that could have been published, with missing readings kept as gaps.
    end = max(values, default=None)
    past = [end - half * i for i in range(47, -1, -1)] if end else []
    latest = forecast.filter(pl.col("known_at") == snapshots[-1]) if snapshots else forecast

    return {
        "generated": now,
        "started": started,
        "last_snapshot": snapshots[-1] if snapshots else None,
        "gaps": [{"start": a, "hours": (b - a) / HOUR} for a, b in pairwise([*snapshots, now])],
        "hours": coverage(snapshots, now, started),
        "feeds": feeds,
        "issues": [
            {"fatal": issue.fatal, "message": issue.message}
            for issue in quality.check_live(day, now)
        ],
        "actual": [{"at": at, "value": values.get(at)} for at in past],
        "forecast": [
            {"at": at, "value": value}
            for at, value in latest.sort("valid_at").select("valid_at", "value").iter_rows()
        ],
        "issued_at": None if issued is None else issued["issued_at"][0],
        "issued_count": issued_count,
        "scores": scores,
        "challenge": challenge,
        "ranges_trial": ranges_trial,
        "drift": drift,
        "look_back": look_back or [],
        "charging": charging,
        "cleanest": None if issued is None else cleanest(issued, now),
        "challenger_at": None if challenger is None else challenger["issued_at"][0],
        "challenger": []
        if challenger is None
        else [
            {"at": at, "value": round(value, 1)}
            for at, value in challenger.sort("valid_at").select("valid_at", "forecast").iter_rows()
        ],
        "issued": []
        if issued is None
        else [
            {"at": at, "value": round(value, 1), "low": round(low, 1), "high": round(high, 1)}
            for at, value, low, high in issued.sort("valid_at")
            .select("valid_at", "forecast", "low_80", "high_80")
            .iter_rows()
        ],
    }


def render(summary: dict, page: str = "dashboard") -> str:
    """One self-contained page: `dashboard` or `status`."""

    def read(name: str) -> str:
        return files(__package__).joinpath("pages", name).read_text(encoding="utf-8")

    text = json.dumps(summary, default=lambda moment: moment.isoformat(), allow_nan=False)
    html = read(f"{page}.html").replace("__STYLE__", read("style.css"))
    html = html.replace("__SHARED__", read("shared.js"))
    html = html.replace("__SCHEDULE__", read("schedule.js"))
    # "<" is escaped so that no value can close the script tag.
    return html.replace("__SUMMARY__", text.replace("<", "\\u003c"))


def write(root: Path, out: Path, now: datetime) -> Path:
    data = store.recent(root, now, hours=24 * DAYS)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    forecasts = store.forecast_files(root)
    newest = pl.read_parquet(forecasts[-1]) if forecasts else None
    scores = challenge = ranges_trial = leaning = look_back = charging = None
    if forecasts:
        from . import drift, schedule, scoreboard  # need the "model" extra, unlike the rest

        rows = scoreboard.load(root, now)
        scores = scoreboard.summary(rows)
        challenge = scoreboard.challenge(rows, root, TRIAL)
        ranges_trial = scoreboard.ranges_trial(rows, root)
        look_back = scoreboard.look_back(rows, now)
        charging = {
            "cases": schedule.load_setup()["cases"],
            "live": scoreboard.charging(root, now),
        }
        leaning = drift.live(rows, drift.load_setup(), now)
        if leaning and leaning["alarm"]:
            print(f"::warning::{drift.live_report(leaning)}")
    rivals = store.forecast_files(root, CHALLENGER)
    # An old forecast beside today's others would mislead.
    rival = pl.read_parquet(rivals[-1]) if rivals else None
    if rival is not None and now - rival["issued_at"][0] > 3 * HOUR:
        rival = None
    summary = summarise(
        data,
        now,
        store.first_snapshot(root),
        newest,
        len(forecasts),
        scores,
        rival,
        challenge,
        ranges_trial,
        leaning,
        look_back,
        charging,
    )
    path.write_text(render(summary), encoding="utf-8")
    (out / "status.html").write_text(render(summary, "status"), encoding="utf-8")
    return path
