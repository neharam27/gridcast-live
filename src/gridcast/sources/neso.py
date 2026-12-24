"""NESO Carbon Intensity API: national actuals and the official 48-hour forecast."""

from datetime import datetime, timedelta

import polars as pl

from ..http import get_json
from ..schema import frame, parse_utc

BASE = "https://api.carbonintensity.org.uk/intensity"
SOURCE = "neso"


def _iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%MZ")


def parse_forecast(payload: dict, now: datetime) -> pl.DataFrame:
    """The operator's forecast as it stood at `now`, for periods that have not started."""
    return frame(
        [
            {
                "source": SOURCE,
                "series": "carbon_forecast",
                "valid_at": parse_utc(item["from"]),
                "value": item["intensity"]["forecast"],
                "known_at": now,
                "known_at_kind": "observed",
                "collected_at": now,
            }
            for item in payload["data"]
            if item["intensity"]["forecast"] is not None and parse_utc(item["from"]) >= now
        ]
    )


def parse_actual(payload: dict, now: datetime, live: bool) -> pl.DataFrame:
    """Actual intensity.

    The API gives no publication time. Live rows use the time we saw them. Backfilled
    rows assume one half-hour of delay after the period ends.

    The API's historical `forecast` field is ignored on purpose: it does not say when
    that forecast was issued, so it cannot be used as a fair benchmark.
    """
    rows = []
    for item in payload["data"]:
        value = item["intensity"]["actual"]
        if value is None:
            continue
        rows.append(
            {
                "source": SOURCE,
                "series": "carbon_actual",
                "valid_at": parse_utc(item["from"]),
                "value": value,
                "known_at": now if live else parse_utc(item["to"]) + timedelta(minutes=30),
                "known_at_kind": "observed" if live else "assumed",
                "collected_at": now,
            }
        )
    return frame(rows)


def live(client, now: datetime) -> pl.DataFrame:
    forecast = get_json(client, f"{BASE}/{_iso(now)}/fw48h")
    # Eight days, because the model also looks at the same time a week earlier.
    recent = get_json(client, f"{BASE}/{_iso(now - timedelta(days=8))}/{_iso(now)}")
    return pl.concat([parse_forecast(forecast, now), parse_actual(recent, now, live=True)])


def history(client, start: datetime, end: datetime, now: datetime) -> pl.DataFrame:
    # Starting one minute in excludes the period that ends exactly at `start`.
    payload = get_json(client, f"{BASE}/{_iso(start + timedelta(minutes=1))}/{_iso(end)}")
    return parse_actual(payload, now, live=False).filter(
        pl.col("valid_at").is_between(start, end, closed="left")
    )
