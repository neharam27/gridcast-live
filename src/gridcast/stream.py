"""Kafka-protocol producer and consumer (run against Redpanda locally)."""

import json
import math
from datetime import datetime, timedelta

import polars as pl
from confluent_kafka import (
    OFFSET_BEGINNING,
    Consumer,
    KafkaError,
    KafkaException,
    Producer,
    TopicPartition,
)
from confluent_kafka.admin import AdminClient, NewTopic

from .schema import KEY, SCHEMA, parse_utc
from .warehouse import Warehouse

BROKER = "127.0.0.1:19092"
TOPIC = "gridcast.observations"
PARTITIONS = 3
TIMES = ("valid_at", "known_at", "collected_at")
KINDS = {"observed", "published", "assumed"}
CLOCK_SLACK = timedelta(minutes=5)


def encode(row: dict) -> tuple[bytes, bytes]:
    """Return (key, value). Versions of one observation share a key, hence a partition."""
    body = {k: v.isoformat() if isinstance(v, datetime) else v for k, v in row.items()}
    return "|".join(body[k] for k in KEY).encode(), json.dumps(body).encode()


def decode(payload: bytes) -> dict:
    """Parse and validate one message, raising ValueError if it cannot be trusted."""
    try:
        row = json.loads(payload)
    except ValueError as error:
        raise ValueError("not JSON") from error
    if not isinstance(row, dict) or set(row) != set(SCHEMA):
        raise ValueError("wrong fields")
    for name in ("source", "series"):
        if not isinstance(row[name], str) or not row[name]:
            raise ValueError(f"bad {name}")
    if row["known_at_kind"] not in KINDS:
        raise ValueError("bad known_at_kind")
    value = row["value"]
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("value is not a finite number")
    for name in TIMES:
        try:
            row[name] = parse_utc(row[name])
        except (TypeError, ValueError) as error:
            raise ValueError(f"bad {name}") from error
    if row["known_at"] > row["collected_at"] + CLOCK_SLACK:
        raise ValueError("known_at is later than collected_at")
    return row


class ChangeFilter:
    """Drop polled values that repeat the last one sent.

    A repeat carries no information: `as_of` returns the same value with or without it.
    """

    def __init__(self, keep: timedelta = timedelta(days=3)):
        self.keep = keep
        self.last: dict[tuple, float] = {}

    def __call__(self, data: pl.DataFrame, now: datetime) -> pl.DataFrame:
        self.last = {k: v for k, v in self.last.items() if k[2] >= now - self.keep}
        data = data.sort("known_at")
        fresh = []
        for *key, value in data.select(*KEY, "value").iter_rows():
            fresh.append(self.last.get(tuple(key)) != value)
            self.last[tuple(key)] = value
        return data.filter(pl.Series(fresh, dtype=pl.Boolean))


def ensure_topic(broker: str, topic: str = TOPIC) -> None:
    admin = AdminClient({"bootstrap.servers": broker})
    new = NewTopic(topic, num_partitions=PARTITIONS, replication_factor=1)
    try:
        admin.create_topics([new], request_timeout=15)[topic].result(20)
    except KafkaException as error:
        if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise


def publish(producer: Producer, data: pl.DataFrame, topic: str = TOPIC) -> int:
    """Send rows and wait until the broker has confirmed every one of them."""
    errors = []

    def confirm(error, _):
        if error:
            errors.append(error)

    for row in data.iter_rows(named=True):
        key, value = encode(row)
        while True:
            try:
                producer.produce(topic, value=value, key=key, on_delivery=confirm)
                break
            except BufferError:  # local queue full: let deliveries drain
                producer.poll(0.5)
        producer.poll(0)
    unsent = producer.flush(60)
    if errors or unsent:
        reason = errors[0] if errors else "timed out"
        raise RuntimeError(f"{len(errors) + unsent} messages not delivered: {reason}")
    return data.height


def make_producer(broker: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": broker,
            "enable.idempotence": True,  # implies acks=all, no reordering on retry
            "compression.type": "zstd",
            "linger.ms": 20,
        }
    )


def consume(
    warehouse: Warehouse,
    broker: str,
    topic: str = TOPIC,
    batch: int = 5000,
    drain: bool = False,
) -> tuple[int, int]:
    """Copy the topic into DuckDB. Returns (accepted, rejected).

    Runs forever, or with `drain` stops at what was the end of the topic on starting.
    """
    consumer = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": "unused",  # required by the client; positions live in DuckDB instead
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    accepted = rejected = 0
    try:
        metadata = consumer.list_topics(topic, timeout=15)
        info = metadata.topics[topic]
        if info.error:
            raise KafkaException(info.error)
        # A rebuilt broker restarts its offsets, so positions are only valid per cluster.
        stream = f"{metadata.cluster_id}/{topic}"
        saved = warehouse.offsets(stream)
        consumer.assign(
            [TopicPartition(topic, p, saved.get(p, OFFSET_BEGINNING)) for p in info.partitions]
        )
        remaining = {}
        if drain:
            for p in info.partitions:
                low, high = consumer.get_watermark_offsets(TopicPartition(topic, p), timeout=15)
                if saved.get(p, low) < high:
                    remaining[p] = high
        while remaining or not drain:
            messages = consumer.consume(batch, timeout=1.0)
            rows, rejects, offsets = [], [], {}
            for message in messages:
                if message.error():
                    if message.error().fatal() or not message.error().retriable():
                        raise KafkaException(message.error())
                    continue
                part, position, payload = message.partition(), message.offset(), message.value()
                try:
                    rows.append(decode(payload or b""))
                except ValueError as error:
                    text = (payload or b"").decode("utf-8", "replace")
                    rejects.append((part, position, str(error), text))
                offsets[part] = position + 1
            if offsets:
                warehouse.apply(stream, rows, rejects, offsets)
                accepted += len(rows)
                rejected += len(rejects)
                remaining = {p: e for p, e in remaining.items() if offsets.get(p, 0) < e}
        return accepted, rejected
    finally:
        consumer.close()
