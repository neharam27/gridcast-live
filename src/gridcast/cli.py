"""Command line for collection, history and streaming. See `gridcast --help`."""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from . import features, quality, report, store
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
POLL_SECONDS = {"elexon": 300, "neso": 300, "openmeteo": 3600}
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


def publish_live(client, broker: str, once: bool) -> list[str]:
    """Poll the sources and stream every new or changed value."""
    from . import stream

    stream.ensure_topic(broker)
    producer, changed = stream.make_producer(broker), stream.ChangeFilter()
    due = dict.fromkeys(LIVE, 0.0)
    failed = []
    while True:
        for name in LIVE:
            if time.monotonic() < due[name]:
                continue
            due[name] = time.monotonic() + POLL_SECONDS[name]
            now = datetime.now(UTC).replace(microsecond=0)
            try:
                data = LIVE[name](client, now)
            except Exception as error:  # an API outage must not stop the other sources
                failed.append(name)
                print(f"{name}: FAILED {type(error).__name__}: {error}", file=sys.stderr)
                continue
            sent = stream.publish(producer, changed(data, now))
            print(f"{now:%H:%M:%S} {name}: {sent} new of {data.height}", flush=True)
        if once:
            return failed
        time.sleep(max(0.0, min(due.values()) - time.monotonic()))


def replay(root: Path, broker: str, start: datetime, end: datetime) -> int:
    """Stream stored rows in the order they became known."""
    from . import stream

    stream.ensure_topic(broker)
    window = pl.col("known_at").is_between(start, end, closed="left")
    data = store.scan(root).filter(window).sort("known_at").collect()
    return stream.publish(stream.make_producer(broker), data)


def check_live(root: Path, now: datetime) -> bool:
    """Report on the newest snapshots. Returns False if the operator's forecast was not saved."""
    issues = quality.check_live(store.recent(root, now), now)
    lines = [f"- {'**ERROR** ' if i.fatal else ''}{i.message}" for i in issues]
    report = "\n".join(
        [f"Data checks at {now:%Y-%m-%d %H:%M} UTC", "", *(lines or ["- all passed"])]
    )
    print(report)
    if "GITHUB_ACTIONS" in os.environ:
        for issue in issues:
            print(f"::{'error' if issue.fatal else 'warning'}::{issue.message}")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as file:
            file.write(report + "\n")
    return not any(issue.fatal for issue in issues)


def check_history(root: Path, start: datetime, end: datetime) -> None:
    window = pl.col("valid_at").is_between(start, end, closed="left")
    data = store.scan(root, "history").filter(window).collect()
    bad = quality.bad_values(data)
    gaps = quality.missing(data, start, end)
    print(f"{data.height:,} rows, {bad.height:,} bad readings, {gaps.height:,} missing half-hours")
    for title, table in (
        ("Bad", bad.group_by("check", "series")),
        ("Missing", gaps.group_by("series")),
    ):
        summary = table.agg(
            pl.len().alias("count"),
            pl.col("valid_at").min().alias("first"),
            pl.col("valid_at").max().alias("last"),
        )
        print(title, summary.sort(pl.all().exclude("count", "first", "last")), sep="\n")


def build_features(root: Path, start: datetime, end: datetime, out: Path) -> None:
    table = features.build(store.scan(root).collect(), features.origins(start, end))
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    times = table["origin"].n_unique()
    print(f"{table.height:,} rows, {table.width} columns, {times:,} issue times")
    share = table.null_count() / table.height
    for name, empty in sorted(share.row(0, named=True).items(), key=lambda item: -item[1]):
        if empty:
            print(f"  {name}: {empty:.1%} missing")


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
    streaming = argparse.ArgumentParser(add_help=False)
    streaming.add_argument("--broker", default="127.0.0.1:19092")
    live = commands.add_parser("publish", parents=[streaming], help="stream live data")
    live.add_argument("--once", action="store_true", help="poll each source once, then exit")
    again = commands.add_parser("replay", parents=[streaming], help="stream stored data")
    again.add_argument("--start", type=_day, required=True)
    again.add_argument("--end", type=_day, required=True)
    sink = commands.add_parser("consume", parents=[streaming], help="copy the stream to DuckDB")
    sink.add_argument("--db", type=Path, help="default: <data>/gridcast.duckdb")
    sink.add_argument("--drain", action="store_true", help="stop once caught up")
    build = commands.add_parser("features", help="build the model-ready table")
    build.add_argument("--start", type=_day, required=True)
    build.add_argument("--end", type=_day, required=True)
    build.add_argument("--out", type=Path, help="default: <data>/features.parquet")
    test = commands.add_parser("backtest", help="score the models on past data")
    test.add_argument("--features", type=Path, help="default: <data>/features.parquet")
    test.add_argument("--out", type=Path, default=Path("results/backtest.md"))
    spread = commands.add_parser("ranges", help="score forecast ranges (run backtest first)")
    spread.add_argument("--features", type=Path, help="default: <data>/features.parquet")
    spread.add_argument("--model", default="hybrid", help="model to put ranges around")
    spread.add_argument("--out", type=Path, default=Path("results/ranges.md"))
    moving = commands.add_parser("adaptive", help="test self-adjusting ranges (run backtest first)")
    moving.add_argument("--out", type=Path, default=Path("results/adaptive.md"))
    lean = commands.add_parser("drift", help="test the drift alarm (run backtest and ranges first)")
    lean.add_argument("--out", type=Path, default=Path("results/drift.md"))
    zero = commands.add_parser("zeroshot", help="forecast past data with a pretrained model")
    zero.add_argument("name", help="Hugging Face name, such as amazon/chronos-3-small")
    zero.add_argument("--no-covariates", action="store_true", help="use past carbon readings only")
    zero.add_argument("--every", type=int, default=1, help="use one issue time in this many")
    zero.add_argument("--batch", type=int, default=64)
    against = commands.add_parser("compare", help="compare zero-shot forecasts with the hybrid")
    against.add_argument("--out", type=Path, default=Path("results/zeroshot.md"))
    both = commands.add_parser("combine", help="test combining the hybrid with Chronos-3")
    both.add_argument("--model", default="chronos-3-small")
    both.add_argument("--out", type=Path, default=Path("results/combination.md"))
    plug = commands.add_parser("schedule", help="test car charging plans (run zeroshot first)")
    plug.add_argument("--out", type=Path, default=Path("results/schedule.md"))
    less = commands.add_parser("ablation", help="retrain without each data source (takes long)")
    less.add_argument("--out", type=Path, default=Path("results/ablation.md"))
    last = commands.add_parser("final", help="the one test on the locked period")
    last.add_argument("--out", type=Path, default=Path("results/final.md"))
    last.add_argument(
        "--rehearse", action="store_true", help="use January to June 2026, and write no results"
    )
    fixes = commands.add_parser("variants", help="test fixes for the hybrid's very low forecasts")
    fixes.add_argument("--out", type=Path, default=Path("results/variants.md"))
    fit = commands.add_parser("train", help="train the live model (run backtest first)")
    fit.add_argument("--features", type=Path, help="default: <data>/features.parquet")
    fit.add_argument("--models", type=Path, default=Path("models"))
    send = commands.add_parser("issue", help="forecast from the newest snapshot and save it")
    send.add_argument("--models", type=Path, default=Path("models"))
    commands.add_parser("adjust", help="issue the newest forecast with self-adjusting ranges")
    rival = commands.add_parser("challenge", help="issue a pretrained model's forecast as well")
    rival.add_argument("--history", type=Path, required=True, help="folder for downloaded history")
    commands.add_parser("score", help="score the live forecasts against NESO's")
    page = commands.add_parser("report", help="write the status page")
    page.add_argument("--out", type=Path, required=True, help="folder for index.html")
    test = commands.add_parser("check", help="check data quality")
    test.add_argument("--live", action="store_true", help="check the newest snapshots instead")
    test.add_argument("--start", type=_day)
    test.add_argument("--end", type=_day)
    args = parser.parse_args()

    now = datetime.now(UTC).replace(microsecond=0)
    if args.command == "features":
        out = args.out or args.data / "features.parquet"
        build_features(args.data, args.start, args.end, out)
        return 0
    if args.command == "backtest":
        from . import backtest
        from .models import MODELS

        table = pl.read_parquet(args.features or args.data / "features.parquet")
        predictions = backtest.run(table, MODELS)
        predictions.write_parquet(args.data / "backtest.parquet")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(backtest.report(predictions), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        return 0
    if args.command == "ranges":
        from . import ranges

        table = pl.read_parquet(args.features or args.data / "features.parquet")
        points = pl.read_parquet(args.data / "backtest.parquet").rename({args.model: "point"})
        result = ranges.run(table, points)
        result.write_parquet(args.data / "ranges.parquet")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(ranges.report(result), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        return 0
    if args.command == "adaptive":
        from . import adaptive, adjust

        table = pl.read_parquet(args.data / "features.parquet")
        points = pl.read_parquet(args.data / "backtest.parquet").rename({"hybrid": "point"})
        result = adaptive.run(table, points)
        result.write_parquet(args.data / "adaptive.parquet")
        args.out.write_text(adaptive.report(result), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        print(adjust.save_setup(points, Path("models/ranges.json"))["name"])
        return 0
    if args.command == "drift":
        from . import drift

        known = pl.read_parquet(
            args.data / "features.parquet", columns=["origin", "step", "target_known_at"]
        )
        points = pl.read_parquet(args.data / "backtest.parquet").rename({"hybrid": "point"})
        ranges = pl.read_parquet(args.data / "ranges.parquet")
        result = drift.run(points, known)
        spread = ranges.filter(pl.col("method") == "fixed", pl.col("level") == 0.8)
        args.out.write_text(drift.report(result, spread), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        drift.save_setup(result["setup"])
        return 0
    if args.command == "zeroshot":
        from . import foundation

        known = store.scan(args.data, "history").collect()
        result = foundation.backtest(
            foundation.load(args.name),
            known,
            every=args.every,
            use_covariates=not args.no_covariates,
            batch_size=args.batch,
        )
        label = args.name.split("/")[-1] + (", carbon only" if args.no_covariates else "")
        path = args.data / "zeroshot" / f"{label}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        result.write_parquet(path)
        print(path)
        return 0
    if args.command == "compare":
        from . import foundation

        files = sorted((args.data / "zeroshot").glob("*.parquet"))
        text = foundation.report(
            {path.stem: pl.read_parquet(path) for path in files},
            pl.read_parquet(args.data / "backtest.parquet"),
            pl.read_parquet(args.data / "ranges.parquet"),
        )
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        return 0
    if args.command == "combine":
        from . import combine

        table = combine.join(
            pl.read_parquet(args.data / "backtest.parquet"),
            pl.read_parquet(args.data / "zeroshot" / f"{args.model}.parquet"),
            pl.read_parquet(args.data / "ranges.parquet"),
        )
        args.out.write_text(combine.report(table), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        print(combine.save_weights(table, Path("models/combination.json")))
        return 0
    if args.command == "schedule":
        from . import combine, figures, schedule

        table = combine.join(
            pl.read_parquet(args.data / "backtest.parquet"),
            pl.read_parquet(args.data / "zeroshot" / "chronos-3-small.parquet"),
            pl.read_parquet(args.data / "ranges.parquet"),
        )
        readings = pl.read_parquet(args.data / "features.parquet", columns=["valid_at", "target"])
        rows = schedule.run(combine.points(table), readings)
        args.out.write_text(schedule.report(rows), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        content = schedule.setup(rows, readings)
        schedule.save_setup(content)
        figures.save(content["cases"], Path("docs"))
        return 0
    if args.command == "ablation":
        from . import ablation

        folder = args.data / "ablation"
        ablation.backtest(pl.read_parquet(args.data / "features.parquet"), folder)
        rows = ablation.load(folder, pl.read_parquet(args.data / "backtest.parquet"))
        args.out.write_text(ablation.report(rows), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        return 0
    if args.command == "final":
        from . import final

        if args.rehearse:
            start, end = datetime(2026, 1, 1, tzinfo=UTC), final.HOLDOUT
            print(final.run(args.data, args.data / "rehearsal", start, end))
            return 0
        if args.out.exists():
            parser.error(f"the final test was already run: see {args.out}")
        args.out.write_text(
            final.run(args.data, args.data / "final"), encoding="utf-8", newline="\n"
        )
        print(args.out.read_text(encoding="utf-8"))
        return 0
    if args.command == "variants":
        from . import backtest, variants

        table = pl.read_parquet(args.data / "features.parquet")
        rows = backtest.run(table, variants.CANDIDATES)
        rows = variants.apply_floor(rows)
        rows.write_parquet(args.data / "variants.parquet")
        args.out.write_text(variants.report(rows), encoding="utf-8", newline="\n")
        print(args.out.read_text(encoding="utf-8"))
        return 0
    if args.command == "train":
        from . import live

        table = pl.read_parquet(args.features or args.data / "features.parquet")
        errors = pl.read_parquet(args.data / "backtest.parquet").select(
            "step", error=pl.col("target") - pl.col("hybrid")
        )
        model = live.train(table, errors.drop_nulls(), now)
        print(f"{model.save(args.models)}, outcomes until {model.trained_until:%Y-%m-%d %H:%M}")
        return 0
    if args.command == "issue":
        from . import live

        print(live.issue(args.data, args.models, now))
        return 0
    if args.command == "adjust":
        from . import adjust

        print(adjust.issue(args.data, Path("models/ranges.json"), now))
        return 0
    if args.command == "challenge":
        from . import challenger, combine, foundation

        end = now.replace(hour=0, minute=0, second=0) - timedelta(days=1)
        start = end - timedelta(days=challenger.DAYS - 2)
        with make_client() as client:
            # One day at a time, so that finished days are never downloaded again.
            for day, after in chunks(start, end, 1):
                if backfill(args.history, client, challenger.SOURCES, day, after, now):
                    print(f"History for {day:%Y-%m-%d} is incomplete", file=sys.stderr)
        challenger.trim(args.history, now)
        name = f"amazon/{challenger.NAME}"
        pipeline = foundation.load(name, "cpu", challenger.REVISION)
        # Downloading and loading take time, and the forecast must not cover the past.
        now = datetime.now(UTC).replace(microsecond=0)
        path = challenger.issue(args.data, args.history, now, pipeline)
        print(path)
        now = datetime.now(UTC).replace(microsecond=0)
        try:
            print(combine.issue(args.data, path, Path("models/combination.json"), now))
        except FileNotFoundError as error:
            # The partner's forecast is still worth keeping.
            print(f"::warning::No combination: {error}")
        return 0
    if args.command == "score":
        from . import drift, schedule, scoreboard

        rows = scoreboard.load(args.data, now)
        print(scoreboard.report(scoreboard.summary(rows)))
        rival = scoreboard.challenge(rows, args.data, report.TRIAL)
        print(scoreboard.challenge_report(rival))
        print(scoreboard.ranges_report(scoreboard.ranges_trial(rows, args.data)))
        print(drift.live_report(drift.live(rows, drift.load_setup(), now)))
        print(schedule.live_report(scoreboard.charging(args.data, now)))
        return 0
    if args.command == "report":
        print(report.write(args.data, args.out, now))
        return 0
    if args.command == "check" and args.live:
        return 0 if check_live(args.data, now) else 1
    if args.command in ("check", "status"):
        with pl.Config(
            ascii_tables=True,
            tbl_hide_column_data_types=True,
            tbl_rows=-1,
            tbl_cols=-1,
            tbl_width_chars=140,
            fmt_str_lengths=40,
        ):
            if args.command == "status":
                print(status(args.data))
            elif args.start and args.end:
                check_history(args.data, args.start, args.end)
            else:
                parser.error("check needs --live, or both --start and --end")
        return 0
    if args.command == "replay":
        print(f"{replay(args.data, args.broker, args.start, args.end):,} rows sent")
        return 0
    if args.command == "consume":
        from .stream import consume
        from .warehouse import Warehouse

        with Warehouse(args.db or args.data / "gridcast.duckdb") as warehouse:
            try:
                accepted, rejected = consume(warehouse, args.broker, drain=args.drain)
                print(f"{accepted:,} accepted, {rejected:,} rejected")
            except KeyboardInterrupt:
                print("stopped")
        return 0
    with make_client() as client:
        if args.command == "publish":
            try:
                failed = publish_live(client, args.broker, args.once)
            except KeyboardInterrupt:
                return 0
        elif args.command == "collect":
            failed = collect(args.data, client, now)
        else:
            if not args.start < args.end <= now:
                parser.error("need start < end, with end not in the future")
            failed = backfill(args.data, client, args.only, args.start, args.end, now)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
