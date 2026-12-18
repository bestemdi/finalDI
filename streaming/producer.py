"""Producer: читает циклы из PostgreSQL (raw_cycles) и отправляет в Kafka.

- маршрутизация: ключ ds:unit -> один двигатель всегда в одной партиции (порядок циклов сохраняется);
  сообщения, не доставленные после повторов, уходят в DLQ-топик;
- асинхронная отправка с delivery-callback, повторы (retries + idempotence) и повтор при заполнении очереди.

Запуск:  python -m streaming.producer --ds FD001 --units 1 2 3
"""
import argparse
import json
import time

from .config import BOOTSTRAP, TOPIC, DLQ_TOPIC

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def route_key(ds, unit):
    return f"{ds}:{unit}"


def build_message(ds, row):
    rec = dict(zip(COLS, row))
    rec["ds"] = ds
    return route_key(ds, rec["unit"]), json.dumps(rec)


def fetch_rows(conn, ds, units=None, limit=None):
    sql = f"SELECT {', '.join(COLS)} FROM raw_cycles WHERE ds=%s"
    params = [ds]
    if units:
        sql += " AND unit = ANY(%s)"
        params.append(list(units))
    sql += " ORDER BY cycle, unit"
    if limit:
        sql += f" LIMIT {int(limit)}"
    with conn.cursor() as cur:
        cur.execute(sql, params)
        yield from cur.fetchall()


def send_all(producer, messages, topic=TOPIC, dlq=DLQ_TOPIC, max_queue_retries=50):
    stats = {"delivered": 0, "failed": 0}

    def on_delivery(err, msg):
        if err is not None:
            stats["failed"] += 1
            producer.produce(dlq, key=msg.key(), value=msg.value())
        else:
            stats["delivered"] += 1

    for key, value in messages:
        for _ in range(max_queue_retries):
            try:
                producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
                break
            except BufferError:
                producer.poll(0.5)
        producer.poll(0)
    producer.flush()
    return stats


def make_producer(bootstrap=BOOTSTRAP):
    from confluent_kafka import Producer
    return Producer({"bootstrap.servers": bootstrap, "acks": "all", "enable.idempotence": True,
                     "retries": 5, "retry.backoff.ms": 200, "linger.ms": 10,
                     "delivery.timeout.ms": 30000})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="FD001")
    ap.add_argument("--units", type=int, nargs="*")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from feature_store.db import get_conn
    from .admin import ensure_topics
    ensure_topics()
    conn = get_conn()
    t0 = time.time()
    try:
        msgs = (build_message(a.ds, r) for r in fetch_rows(conn, a.ds, a.units, a.limit))
        print(send_all(make_producer(), msgs), f"{time.time()-t0:.1f}s")
    finally:
        conn.close()
