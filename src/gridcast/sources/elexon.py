"""Elexon Insights API: generation by fuel, and wind and demand forecasts."""

from datetime import datetime, timedelta

import polars as pl

from ..http import get_json
from ..schema import frame, parse_utc

BASE = "https://data.elexon.co.uk/bmrs/api/v1/datasets"
SOURCE = "elexon"


def _iso(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%MZ")


def parse(payload: dict, now: datetime) -> pl.DataFrame:
    rows = []
    for item in payload["data"]:
        dataset = item["dataset"]
        if dataset in ("FUELHH", "FUELINST"):
            series, value = f"{dataset.lower()}_{item['fuelType'].lower()}", item["generation"]
        elif dataset == "WINDFOR":
            series, value = "wind_forecast", item["generation"]
        elif dataset == "NDF":
            if item.get("boundary", "N") != "N":  # N is the national total
                continue
            series, value = "demand_forecast", item["demand"]
        else:
            raise ValueError(f"Unexpected Elexon dataset: {dataset}")
        if value is None:
            continue
        # Forecast issues also list periods already under way, sometimes with zeros.
        started = parse_utc(item["startTime"]) < parse_utc(item["publishTime"])
        if dataset in ("WINDFOR", "NDF") and started:
            continue
        rows.append(
            {
                "source": SOURCE,
                "series": series,
                "valid_at": parse_utc(item["startTime"]),
                "value": value,
                "known_at": parse_utc(item["publishTime"]),
                "known_at_kind": "published",
                "collected_at": now,
            }
        )
    return frame(rows)


def _published(client, dataset: str, start: datetime, end: datetime, now: datetime):
    params = {
        "publishDateTimeFrom": _iso(start),
        "publishDateTimeTo": _iso(end),
        "format": "json",
    }
    return parse(get_json(client, f"{BASE}/{dataset}", params), now)


def live(client, now: datetime) -> pl.DataFrame:
    """Recent generation, plus only the newest issue of each forecast."""
    fuel = _published(client, "FUELINST", now - timedelta(hours=2), now, now)
    wind = _published(client, "WINDFOR", now - timedelta(hours=12), now, now)
    demand = _published(client, "NDF", now - timedelta(hours=2), now, now)
    newest = [f.filter(pl.col("known_at") == pl.col("known_at").max()) for f in (wind, demand)]
    return pl.concat([fuel, *newest])


def fuel_history(client, start: datetime, end: datetime, now: datetime) -> pl.DataFrame:
    params = {
        "settlementDateFrom": start.date().isoformat(),
        # Settlement days follow UK local time, so take a day either side and trim.
        "settlementDateTo": end.date().isoformat(),
        "format": "json",
    }
    return parse(get_json(client, f"{BASE}/FUELHH", params), now).filter(
        pl.col("valid_at").is_between(start, end, closed="left")
    )


def wind_history(client, start: datetime, end: datetime, now: datetime) -> pl.DataFrame:
    return _published(client, "WINDFOR", start, end, now).filter(
        pl.col("known_at").is_between(start, end, closed="left")
    )


def demand_history(client, start: datetime, end: datetime, now: datetime) -> pl.DataFrame:
    """The last demand forecast issued before 00:00, 06:00, 12:00 and 18:00 UTC.

    It is reissued every half-hour; keeping them all would be huge. How far ahead it reaches
    depends on the time of issue (18 to 48 hours), so one a day would misrepresent the rest.
    """
    issues = []
    moment = start + timedelta(hours=5)
    while moment < end:
        hour = _published(client, "NDF", moment, moment + timedelta(hours=1), now)
        issues.append(hour.filter(pl.col("known_at") == pl.col("known_at").max()))
        moment += timedelta(hours=6)
    return pl.concat(issues)
