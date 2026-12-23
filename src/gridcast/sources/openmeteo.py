"""Open-Meteo: live weather forecasts, and past forecasts at a fixed lead time."""

from datetime import datetime, timedelta

import polars as pl

from ..http import get_json
from ..schema import frame, parse_utc

LIVE_URL = "https://api.open-meteo.com/v1/forecast"
HISTORY_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SOURCE = "openmeteo"
VARIABLES = ("wind_speed_100m", "shortwave_radiation", "temperature_2m")
LEAD_DAYS = (1, 2)

# Major wind areas, then solar and demand centres.
SITES = {
    "moray_firth": (57.9, -2.7),
    "south_scotland": (55.5, -4.0),
    "hornsea": (53.9, 1.8),
    "irish_sea": (54.0, -3.5),
    "east_anglia_offshore": (52.5, 2.3),
    "london": (51.5, -0.1),
    "cornwall": (50.4, -4.9),
    "midlands": (52.5, -1.9),
    "manchester": (53.5, -2.2),
}


def _coordinates() -> dict:
    return {
        "latitude": ",".join(str(lat) for lat, _ in SITES.values()),
        "longitude": ",".join(str(lon) for _, lon in SITES.values()),
        "timezone": "GMT",
    }


def parse(payload: list, now: datetime, lead_days: int | None = None) -> pl.DataFrame:
    """Parse one block per site. `lead_days` selects an archived run instead of a live one.

    An archived "previous day N" value came from a run at least N*24h before the hour it
    describes, so it is treated as known at valid_at - N*24h.
    """
    if len(payload) != len(SITES):
        raise ValueError(f"Expected {len(SITES)} sites, got {len(payload)}")
    suffix = f"_previous_day{lead_days}" if lead_days else ""
    rows = []
    for site, block in zip(SITES, payload, strict=True):
        times = [parse_utc(t) for t in block["hourly"]["time"]]
        for variable in VARIABLES:
            values = block["hourly"][variable + suffix]
            for valid_at, value in zip(times, values, strict=True):
                if value is None or (lead_days is None and valid_at < now):
                    continue
                rows.append(
                    {
                        "source": SOURCE,
                        "series": f"{variable}@{site}",
                        "valid_at": valid_at,
                        "value": value,
                        "known_at": valid_at - timedelta(days=lead_days) if lead_days else now,
                        "known_at_kind": "assumed" if lead_days else "observed",
                        "collected_at": now,
                    }
                )
    return frame(rows)


def live(client, now: datetime) -> pl.DataFrame:
    params = _coordinates() | {"hourly": ",".join(VARIABLES), "forecast_days": 4}
    return parse(get_json(client, LIVE_URL, params), now).filter(
        pl.col("valid_at") <= now + timedelta(hours=54)
    )


def history(client, start: datetime, end: datetime, now: datetime) -> pl.DataFrame:
    hourly = [f"{v}_previous_day{d}" for v in VARIABLES for d in LEAD_DAYS]
    params = _coordinates() | {
        "hourly": ",".join(hourly),
        "start_date": start.date().isoformat(),
        "end_date": (end - timedelta(days=1)).date().isoformat(),
    }
    payload = get_json(client, HISTORY_URL, params)
    return pl.concat([parse(payload, now, d) for d in LEAD_DAYS])
