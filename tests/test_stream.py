import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from gridcast.schema import as_of, frame
from gridcast.stream import ChangeFilter, decode, encode
from gridcast.warehouse import Warehouse

NOW = datetime(2026, 12, 23, 6, 0, tzinfo=UTC)


def row(value=1.0, known_at=NOW, valid_at=NOW, series="x", collected_at=None):
    return {
        "source": "s",
        "series": series,
        "valid_at": valid_at,
        "value": value,
        "known_at": known_at,
        "known_at_kind": "observed",
        "collected_at": collected_at or known_at,
    }


def test_message_round_trip():
    key, payload = encode(row(2.5))
    assert decode(payload) == row(2.5)
    assert key == encode(row(9, known_at=NOW + timedelta(hours=1)))[0]


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"value": float("nan")}, "finite"),
        ({"value": None}, "finite"),
        ({"value": True}, "finite"),
        ({"value": "3"}, "finite"),
        ({"series": ""}, "series"),
        ({"known_at_kind": "guess"}, "kind"),
        ({"valid_at": "soon"}, "valid_at"),
        ({"known_at": None}, "known_at"),
        ({"known_at": (NOW + timedelta(hours=1)).isoformat()}, "later"),
        ({"extra": 1}, "fields"),
    ],
)
def test_decode_rejects_bad_messages(change, reason):
    body = json.loads(encode(row())[1]) | change
    with pytest.raises(ValueError, match=reason):
        decode(json.dumps(body).encode())


@pytest.mark.parametrize("payload", [b"", b"{", b"[]", b"\xff"])
def test_decode_rejects_malformed_payloads(payload):
    with pytest.raises(ValueError):
        decode(payload)


def test_change_filter_loses_nothing_that_as_of_can_see():
    polls = [
        frame([row(value, NOW + timedelta(hours=i), series=s) for s in "ab"])
        for i, value in enumerate([1, 1, 2, 2, 1])
    ]
    changed = ChangeFilter()
    kept = pl.concat([changed(p, p["known_at"][0]) for p in polls])
    assert kept.height == 6  # 1, 2, 1 for each series
    for i in range(5):
        when = NOW + timedelta(hours=i)
        want, got = as_of(pl.concat(polls), when), as_of(kept, when)
        assert got.select("series", "value").equals(want.select("series", "value"))


def count(warehouse, table="observations"):
    return warehouse.query(f"SELECT count(*) AS n FROM {table}")["n"][0]


def test_warehouse_ignores_duplicates_and_tracks_offsets():
    with Warehouse(":memory:") as w:
        for _ in range(2):
            w.apply("t", [row(), row()], [(0, 7, "bad", "x")], {0: 8})
        assert count(w) == 1 and count(w, "rejected") == 1
        assert w.offsets("t") == {0: 8} and w.offsets("other") == {}


def test_failed_batch_leaves_no_trace():
    with Warehouse(":memory:") as w:
        w.apply("t", [row()], [], {0: 1})
        with pytest.raises(Exception, match="(?i)null"):
            w.apply("t", [row(series="y")], [], {0: None})
        assert count(w) == 1 and w.offsets("t") == {0: 1}
        w.apply("t", [row(series="y")], [], {0: 2})  # still usable after the failure
        assert count(w) == 2


def test_sql_as_of_matches_python_as_of():
    rows = [
        row(v, NOW + timedelta(hours=h), series=s)
        for s, v, h in [("a", 1, -2), ("a", 2, -1), ("a", 3, 1), ("b", 4, 0), ("c", 5, 2)]
    ]
    with Warehouse(":memory:") as w:
        w.apply("t", rows, [], {0: 5})
        for hours in (-3, -1, 0, 3):
            when = NOW + timedelta(hours=hours)
            got = w.query("SELECT series, value FROM as_of(?::TIMESTAMPTZ) ORDER BY series", [when])
            assert got.rows() == as_of(frame(rows), when).select("series", "value").rows()
