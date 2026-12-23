"""One bitemporal schema for every source.

`valid_at` is the time a value describes. `known_at` is the earliest time a
forecaster could have used it. Every training or evaluation read must filter on
`known_at`, which is what prevents future information leaking into a backtest.
"""

from datetime import UTC, datetime

import polars as pl

UTC_TIME = pl.Datetime("us", "UTC")

SCHEMA = {
    "source": pl.String,
    "series": pl.String,
    "valid_at": UTC_TIME,  # start of the period described
    "value": pl.Float64,
    "known_at": UTC_TIME,
    # observed: we fetched it at that time; published: the provider's timestamp;
    # assumed: derived from a documented rule, used only for backfilled history
    "known_at_kind": pl.String,
    "collected_at": UTC_TIME,
}

KEY = ["source", "series", "valid_at"]


def parse_utc(text: str) -> datetime:
    """Parse an API timestamp. Values without an offset are UTC in all our sources."""
    parsed = datetime.fromisoformat(text)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def as_of(data: pl.DataFrame, when: datetime) -> pl.DataFrame:
    """Return the latest version of each value that was known at `when`."""
    return (
        data.filter(pl.col("known_at") <= when)
        .sort("known_at", "collected_at")
        .unique(subset=KEY, keep="last", maintain_order=True)
        .sort(KEY)
    )
