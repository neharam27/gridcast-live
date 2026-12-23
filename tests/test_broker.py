"""End-to-end tests. They need a broker: `docker compose up -d --wait`, then set GRIDCAST_BROKER."""

import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from gridcast import stream
from gridcast.schema import frame
from gridcast.warehouse import Warehouse

BROKER = os.environ.get("GRIDCAST_BROKER")
pytestmark = pytest.mark.skipif(not BROKER, reason="GRIDCAST_BROKER is not set")
NOW = datetime(2026, 12, 23, 6, 0, tzinfo=UTC)

# Reports after a few commits, so the test can kill it while it is certainly working.
CONSUME = """
import sys
from gridcast.stream import consume
from gridcast.warehouse import Warehouse
class Reporting(Warehouse):
    commits = 0
    def apply(self, *args):
        super().apply(*args)
        self.commits += 1
        if self.commits == 5:
            print("working", flush=True)
with Reporting(sys.argv[1]) as w:
    consume(w, sys.argv[2], sys.argv[3], batch=200)
"""


def rows(n):
    return frame(
        [
            {
                "source": "s",
                "series": f"x{i % 7}",
                "valid_at": NOW + timedelta(minutes=i),
                "value": float(i),
                "known_at": NOW,
                "known_at_kind": "observed",
                "collected_at": NOW,
            }
            for i in range(n)
        ]
    )


@pytest.fixture
def topic():
    name = f"test.{uuid.uuid4().hex}"
    stream.ensure_topic(BROKER, name)
    yield name
    admin = stream.AdminClient({"bootstrap.servers": BROKER})  # must outlive the request
    admin.delete_topics([name])[name].result(20)


def totals(warehouse):
    return warehouse.query("SELECT count(*) AS n, sum(value) AS total FROM observations").row(0)


def test_duplicates_and_bad_messages(topic, tmp_path):
    producer = stream.make_producer(BROKER)
    for _ in range(2):
        stream.publish(producer, rows(500), topic)
    producer.produce(topic, value=b"not json")
    producer.flush(10)
    with Warehouse(tmp_path / "t.duckdb") as w:
        assert stream.consume(w, BROKER, topic, drain=True) == (1000, 1)
        assert totals(w) == (500, sum(range(500)))
        assert stream.consume(w, BROKER, topic, drain=True) == (0, 0)  # resumes at the end


def test_killed_consumer_neither_loses_nor_repeats_rows(topic, tmp_path):
    n, path = 60_000, tmp_path / "t.duckdb"
    stream.publish(stream.make_producer(BROKER), rows(n), topic)
    partial = []
    for delay in (0.0, 0.05, 0.13):  # land at different points in the write cycle
        command = [sys.executable, "-c", CONSUME, str(path), BROKER, topic]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        assert process.stdout.readline().strip() == "working"
        time.sleep(delay)
        process.kill()
        process.communicate()
        with Warehouse(path) as w:
            partial.append(totals(w)[0])
            positions = w.query("SELECT sum(next_position) AS n FROM offsets")["n"][0]
            assert (positions or 0) == partial[-1]  # rows and offsets always agree
    assert 0 < partial[0] < partial[1] < partial[2] < n, partial  # each kill interrupted work
    with Warehouse(path) as w:
        stream.consume(w, BROKER, topic, drain=True)
        assert totals(w) == (n, n * (n - 1) / 2)
