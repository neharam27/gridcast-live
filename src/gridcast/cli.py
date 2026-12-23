"""Command line: `gridcast collect`, `gridcast backfill`, `gridcast status`."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from . import store
from .http import make_client
from .sources import elexon, neso, openmeteo

LIVE = {"neso": neso.live, "elexon": elexon.live, "openmeteo": openmeteo.live}
# name: (function, days per request)
HISTORY = {
    "neso_actual": (neso.history, 28),
    "elexon_fuel": (elexon.fuel_history, 6),
    "elexon_wind": (elexon.wind_history, 7),
    "elexon_demand": (elexon.demand_history, 1),
    "openmeteo": (openmeteo.history, 28),
}
WORKERS = 4  # these are free public services


def collect(root: Path, client, now: datetime) -> list[str]:
    """Save a snapshot of every source. One failing source never blocks the others."""

    def run(name: str) -> int:
        data = LIVE[name](client, now)
        if data.is_empty():
            raise RuntimeError("no rows returned")
        store.write(data, store.live_path(root, name, now))
        return data.height

    failed = []
    with ThreadPoolExecutor(len(LIVE)) as pool:
        futures = {name: pool.submit(run, name) for name in LIVE}
        for name, future in futures.items():
            try:
                print(f"{name}: {future.result()} rows")
            except Exception as error:
                failed.append(name)
                print(f"{name}: FAILED {type(error).__name__}: {error}", file=sys.stderr)
    return failed


def chunks(start: datetime, end: datetime, days: int):
    while start < end:
        stop = min(start + timedelta(days=days), end)
        yield start, stop
        start = stop


def backfill(root: Path, client, names, start, end, now) -> list[str]:
    """Download history in chunks. Finished chunks are skipped, so reruns resume."""
    jobs = []
    for name in names:
        function, days = HISTORY[name]
        for lower, upper in chunks(start, end, days):
            path = store.history_path(root, name, lower, upper)
            if not path.exists():
                jobs.append((name, function, lower, upper, path))

    def run(job) -> int:
        _, function, lower, upper, path = job
        data = function(client, lower, upper, now)
        if data.is_empty():
            raise RuntimeError("no rows returned")
        store.write(data, path)
        return data.height

    failed, rows = [], 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            name, _, lower, *_ = futures[future]
            try:
                rows += future.result()
            except Exception as error:
                failed.append(f"{name} {lower:%Y-%m-%d}")
                print(f"{failed[-1]}: FAILED {type(error).__name__}: {error}", file=sys.stderr)
    print(f"{', '.join(names)}: {len(jobs) - len(failed)}/{len(jobs)} chunks, {rows:,} rows")
    return failed


def status(root: Path) -> pl.DataFrame:
    return (
        store.scan(root)
        .group_by("source", pl.col("series").str.split("@").list.first())
        .agg(
            pl.len().alias("rows"),
            pl.col("valid_at").min().alias("first"),
            pl.col("valid_at").max().alias("last"),
            pl.col("collected_at").max().alias("collected"),
        )
        .sort("source", "series")
        .collect()
    )


def _day(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)


def main() -> int:
    parser = argparse.ArgumentParser(prog="gridcast")
    parser.add_argument("--data", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect", help="save one live snapshot")
    commands.add_parser("status", help="summarise stored data")
    fill = commands.add_parser("backfill", help="download history (end date excluded)")
    fill.add_argument("--start", type=_day, required=True)
    fill.add_argument("--end", type=_day, required=True)
    fill.add_argument("--only", nargs="+", choices=HISTORY, default=list(HISTORY))
    args = parser.parse_args()

    now = datetime.now(UTC).replace(microsecond=0)
    if args.command == "status":
        with pl.Config(
            ascii_tables=True,
            tbl_hide_column_data_types=True,
            tbl_rows=-1,
            tbl_cols=-1,
            tbl_width_chars=140,
            fmt_str_lengths=40,
        ):
            print(status(args.data))
        return 0
    with make_client() as client:
        if args.command == "collect":
            failed = collect(args.data, client, now)
        else:
            if not args.start < args.end <= now:
                parser.error("need start < end, with end not in the future")
            failed = backfill(args.data, client, args.only, args.start, args.end, now)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
