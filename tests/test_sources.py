from datetime import UTC, datetime, timedelta

import httpx
import pytest

from gridcast.http import make_client
from gridcast.sources import elexon, neso, openmeteo

NOW = datetime(2026, 12, 23, 5, 3, tzinfo=UTC)


def period(start, end, forecast, actual):
    intensity = {"forecast": forecast, "actual": actual, "index": "low"}
    return {"from": start, "to": end, "intensity": intensity}


NESO = {
    "data": [
        period("2026-12-23T04:30Z", "2026-12-23T05:00Z", 72, 75),
        period("2026-12-23T05:00Z", "2026-12-23T05:30Z", 70, None),
        period("2026-12-23T05:30Z", "2026-12-23T06:00Z", 68, None),
    ]
}


def test_neso_forecast_keeps_only_periods_that_have_not_started():
    data = neso.parse_forecast(NESO, NOW)
    assert data["value"].to_list() == [68]
    assert data["known_at"].to_list() == [NOW]


def test_neso_actual_skips_missing_and_is_never_known_before_the_period_ends():
    live = neso.parse_actual(NESO, NOW, live=True)
    past = neso.parse_actual(NESO, NOW, live=False)
    assert live["value"].to_list() == past["value"].to_list() == [75]
    assert live["known_at"][0] == NOW
    assert past["known_at"][0] == datetime(2026, 12, 23, 5, 30, tzinfo=UTC)


def elexon_item(dataset, published, **extra):
    base = {"dataset": dataset, "publishTime": published, "startTime": "2026-12-23T06:00:00Z"}
    return base | extra


def test_elexon_parses_each_dataset_and_keeps_only_national_demand():
    published = "2026-12-23T04:43:00Z"
    payload = {
        "data": [
            elexon_item("FUELINST", published, fuelType="CCGT", generation=5485),
            elexon_item("WINDFOR", published, generation=12775),
            elexon_item("NDF", published, demand=22000, boundary="N"),
            elexon_item("NDF", published, demand=900, boundary="B1"),
        ]
    }
    data = elexon.parse(payload, NOW)
    assert dict(zip(data["series"], data["value"], strict=True)) == {
        "fuelinst_ccgt": 5485,
        "wind_forecast": 12775,
        "demand_forecast": 22000,
    }
    assert data["known_at"].unique().to_list() == [datetime(2026, 12, 23, 4, 43, tzinfo=UTC)]


def test_elexon_rejects_unknown_datasets():
    with pytest.raises(ValueError):
        elexon.parse({"data": [elexon_item("OTHER", "2026-12-23T04:43:00Z")]}, NOW)


def test_elexon_live_keeps_only_the_newest_issue_of_each_forecast():
    old, new = "2026-12-23T03:30:00Z", "2026-12-23T04:30:00Z"

    def handler(request):
        name = request.url.path.rsplit("/", 1)[-1]
        extra = {
            "FUELINST": {"fuelType": "WIND", "generation": 1},
            "WINDFOR": {"generation": 1},
            "NDF": {"demand": 1},
        }[name]
        items = [elexon_item(name, t, **extra) for t in (old, new)]
        return httpx.Response(200, json={"data": items})

    with make_client(transport=httpx.MockTransport(handler)) as client:
        data = elexon.live(client, NOW)
    counts = dict(data.group_by("series").len().iter_rows())
    assert counts == {"fuelinst_wind": 2, "wind_forecast": 1, "demand_forecast": 1}


def weather(suffix=""):
    times = ["2026-12-23T05:00", "2026-12-23T06:00"]
    values = {v + suffix: [1.0, 2.0] for v in openmeteo.VARIABLES}
    return [{"hourly": {"time": times} | values} for _ in openmeteo.SITES]


def test_openmeteo_live_drops_past_hours():
    data = openmeteo.parse(weather(), NOW)
    assert data.height == len(openmeteo.SITES) * len(openmeteo.VARIABLES)
    assert data["value"].unique().to_list() == [2.0]


@pytest.mark.parametrize("lead", openmeteo.LEAD_DAYS)
def test_openmeteo_history_is_known_a_fixed_lead_ahead(lead):
    data = openmeteo.parse(weather(f"_previous_day{lead}"), NOW, lead)
    leads = (data["valid_at"] - data["known_at"]).unique().to_list()
    assert leads == [timedelta(days=lead)]


def test_openmeteo_rejects_a_response_with_missing_sites():
    with pytest.raises(ValueError):
        openmeteo.parse(weather()[:-1], NOW)


@pytest.mark.parametrize("dataset, extra", [("WINDFOR", {"generation": 0}), ("NDF", {"demand": 0})])
def test_elexon_drops_forecasts_for_periods_already_started(dataset, extra):
    item = elexon_item(dataset, "2026-12-23T06:15:00Z", **extra)
    assert elexon.parse({"data": [item]}, NOW).is_empty()
