"""DuckDB store fed by the stream.

Rows, rejected messages and stream offsets are committed in one transaction. After a crash the
consumer resumes from the last committed offset, and the primary key absorbs anything the
producer sent twice, so each observation is stored exactly once.
"""

from pathlib import Path

import duckdb
import polars as pl

from .schema import SCHEMA

DDL = """
CREATE TABLE IF NOT EXISTS observations (
    source VARCHAR, series VARCHAR, valid_at TIMESTAMPTZ, value DOUBLE NOT NULL,
    known_at TIMESTAMPTZ, known_at_kind VARCHAR NOT NULL, collected_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (source, series, valid_at, known_at)
);
CREATE TABLE IF NOT EXISTS rejected (
    stream VARCHAR, part INTEGER, position BIGINT, reason VARCHAR, payload VARCHAR,
    PRIMARY KEY (stream, part, position)
);
CREATE TABLE IF NOT EXISTS offsets (
    stream VARCHAR, part INTEGER, next_position BIGINT NOT NULL,
    PRIMARY KEY (stream, part)
);
-- What a forecaster could have seen at `moment`. Same rule as schema.as_of.
CREATE OR REPLACE MACRO as_of(moment) AS TABLE
    SELECT * FROM observations WHERE known_at <= moment
    QUALIFY row_number() OVER (
        PARTITION BY source, series, valid_at ORDER BY known_at DESC, collected_at DESC
    ) = 1;
"""


class Warehouse:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = duckdb.connect(str(path))
        self.db.execute("SET TimeZone = 'UTC'")
        self.db.execute(DDL)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def query(self, sql: str, params=None) -> pl.DataFrame:
        return pl.from_arrow(self.db.sql(sql, params=params).to_arrow_table())

    def offsets(self, stream: str) -> dict[int, int]:
        rows = self.db.execute(
            "SELECT part, next_position FROM offsets WHERE stream = ?", [stream]
        ).fetchall()
        return dict(rows)

    def apply(self, stream: str, rows: list[dict], rejects: list[tuple], offsets: dict[int, int]):
        """Commit one batch. `rejects` holds (partition, position, reason, payload)."""
        self.db.execute("BEGIN")
        try:
            if rows:
                batch = pl.DataFrame(rows, schema=SCHEMA, orient="row")
                self.db.register("batch", batch.to_arrow())
                names = ", ".join(SCHEMA)
                self.db.execute(
                    f"INSERT OR IGNORE INTO observations ({names}) SELECT {names} FROM batch"
                )
                self.db.unregister("batch")
            for part, position, reason, payload in rejects:
                self.db.execute(
                    "INSERT OR IGNORE INTO rejected VALUES (?, ?, ?, ?, ?)",
                    [stream, part, position, reason, payload],
                )
            for part, position in offsets.items():
                self.db.execute(
                    "INSERT OR REPLACE INTO offsets VALUES (?, ?, ?)", [stream, part, position]
                )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
