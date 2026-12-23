from datetime import UTC, datetime, timedelta

import httpx
import polars as pl
import pytest

from gridcast import cli, store
from gridcast.http import get_json, make_client
from gridcast.schema import as_of, frame, parse_utc

NOW = datetime(2026, 12, 23, 5, 3, tzinfo=UTC)


def row(value, known_at, valid_at=NOW, series="x"):
    return {
        "source": "s",
        "series": series,
        "valid_at": valid_at,
        "value": value,
        "known_at": known_at,
        "known_at_kind": "observed",
        "collected_at": known_at,
    }


def test_as_of_returns_latest_known_version_and_hides_the_future():
    hour = timedelta(hours=1)
    data = frame([row(3, NOW + hour), row(1, NOW - 2 * hour), row(2, NOW - hour)])
    assert as_of(data, NOW)["value"].to_list() == [2]
    assert as_of(data, NOW + hour)["value"].to_list() == [3]
    assert as_of(data, NOW - 3 * hour).is_empty()


def test_parse_utc_handles_naive_and_offset_times():
    expected = datetime(2026, 6, 1, 12, tzinfo=UTC)
    for text in ("2026-06-01T12:00", "2026-06-01T12:00Z", "2026-06-01T13:00+01:00"):
        assert parse_utc(text) == expected


def client_returning(*responses):
    queue = list(responses)

    def handler(request):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return make_client(transport=httpx.MockTransport(handler)), queue


def test_http_retries_transient_failures_and_honours_retry_after():
    waits = []
    client, queue = client_returning(
        httpx.Response(429, headers={"Retry-After": "7"}),
        httpx.ConnectError("down"),
        httpx.Response(200, json={"ok": True}),
    )
    assert get_json(client, "https://x.test", sleep=waits.append) == {"ok": True}
    assert waits == [7.0, 2.0] and not queue


def test_http_does_not_retry_client_errors():
    client, queue = client_returning(httpx.Response(400), httpx.Response(200, json={}))
    with pytest.raises(httpx.HTTPStatusError):
        get_json(client, "https://x.test", sleep=lambda _: None)
    assert len(queue) == 1


def test_http_gives_up_after_last_attempt():
    client, _ = client_returning(*[httpx.Response(503)] * 3)
    with pytest.raises(httpx.HTTPStatusError):
        get_json(client, "https://x.test", attempts=3, sleep=lambda _: None)


def test_store_round_trip_and_schema_guard(tmp_path):
    data = frame([row(1.5, NOW)])
    path = store.write(data, store.live_path(tmp_path, "s", NOW))
    assert store.scan(tmp_path).collect().equals(data)
    assert not list(path.parent.glob("*.tmp"))
    with pytest.raises(ValueError):
        store.write(pl.DataFrame({"a": [1]}), tmp_path / "bad.parquet")


def test_scan_of_empty_store_has_the_schema(tmp_path):
    assert store.scan(tmp_path).collect().is_empty()


def test_one_failing_source_does_not_block_the_others(tmp_path, monkeypatch):
    def broken(client, now):
        raise RuntimeError("boom")

    good = lambda client, now: frame([row(1, now)])  # noqa: E731
    monkeypatch.setattr(cli, "LIVE", {"bad": broken, "good": good})
    assert cli.collect(tmp_path, None, NOW) == ["bad"]
    assert store.scan(tmp_path).collect().height == 1


def test_chunks_cover_the_range_without_overlap():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    end = datetime(2024, 1, 10, tzinfo=UTC)
    parts = list(cli.chunks(start, end, 4))
    assert parts[0][0] == start and parts[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:], strict=False))


def test_backfill_resumes_only_missing_chunks(tmp_path, monkeypatch):
    start = datetime(2024, 1, 1, tzinfo=UTC)
    broken_days, calls = {start + timedelta(days=1)}, []

    def fetch(client, lower, upper, now):
        calls.append(lower)
        if lower in broken_days:
            raise RuntimeError("boom")
        return frame([row(1, lower, lower)])

    monkeypatch.setattr(cli, "HISTORY", {"fake": (fetch, 1)})
    args = (tmp_path, None, ["fake"], start, start + timedelta(days=3), NOW)
    assert cli.backfill(*args) == ["fake 2024-01-02"]
    broken_days.clear()
    calls.clear()
    assert cli.backfill(*args) == []
    assert calls == [start + timedelta(days=1)]


def test_status_prints_on_a_windows_console(tmp_path, monkeypatch, capsys):
    store.write(frame([row(1, NOW)]), store.live_path(tmp_path, "s", NOW))
    monkeypatch.setattr("sys.argv", ["gridcast", "--data", str(tmp_path), "status"])
    assert cli.main() == 0
    capsys.readouterr().out.encode("cp1252")
