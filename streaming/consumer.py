"""Consumer: группа распределённых потребителей, смещение фиксируется ТОЛЬКО после успешной записи.

Для каждого сообщения: (опционально) вызов API /predict_raw -> запись в stream_events (PostgreSQL)
-> обновление online-хранилища (Redis) -> commit смещения. При ошибке смещение не фиксируется,
позиция откатывается (seek), сообщение будет обработано повторно. Запись идемпотентна (ON CONFLICT).

Масштабирование:  docker compose -f docker-compose.full.yml up -d --scale consumer=3
"""
import json
import logging
import time

from .config import BOOTSTRAP, TOPIC, GROUP_ID, API_URL, ALERT_THRESHOLD

log = logging.getLogger("consumer")

UPSERT = ("INSERT INTO stream_events (ds, unit, cycle, probability, alert, kafka_partition, kafka_offset) "
          "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (ds, unit, cycle) DO UPDATE SET "
          "probability=EXCLUDED.probability, alert=EXCLUDED.alert, "
          "kafka_partition=EXCLUDED.kafka_partition, kafka_offset=EXCLUDED.kafka_offset, processed_at=now()")
          
SENSOR_MAP = {"s2": "T24", "s3": "T30", "s4": "T50", "s6": "P15", "s7": "P30",
              "s8": "Nf", "s9": "Nc", "s10": "epr", "s11": "Ps30", "s12": "phi",
              "s13": "NRf", "s14": "NRc", "s15": "BPR", "s17": "htBleed",
              "s20": "W31", "s21": "W32"}

def predict(rec, api_url=API_URL):
    """Вызов REST API (POST /predict_raw). Если API_URL пуст, предсказание пропускается.

    API ожидает ds как число 1..4 (FD001..FD004), op_settings списком из 3 значений и
    sensors словарём {имя датчика: значение}.
    """
    if not api_url:
        return None
    import requests
    ds = rec["ds"]
    ds_num = int(ds) if str(ds).isdigit() else int(str(ds)[-1])
    body = {"ds": ds_num, "unit": rec["unit"], "cycle": rec["cycle"],
            "op_settings": [rec["op1"], rec["op2"], rec["op3"]],
            "sensors": {name: rec[col] for col, name in SENSOR_MAP.items()}}
    r = requests.post(f"{api_url}/predict_raw", json=body, timeout=10)
    r.raise_for_status()
    return r.json().get("probability")


def process(rec, conn, online=None, partition=None, offset=None, predictor=predict):
    prob = predictor(rec)
    alert = None if prob is None else prob >= ALERT_THRESHOLD
    with conn.cursor() as cur:
        cur.execute(UPSERT, (rec["ds"], rec["unit"], rec["cycle"], prob, alert, partition, offset))
    conn.commit()
    if online is not None:
        online.put(rec["ds"], rec["unit"], {"last_cycle": rec["cycle"], "probability": prob})


def consume_loop(consumer, handler, max_messages=None, poll_timeout=1.0, retry_sleep=1.0):
    done = 0
    while max_messages is None or done < max_messages:
        msg = consumer.poll(poll_timeout)
        if msg is None:
            if max_messages is not None:
                break
            continue
        if msg.error():
            log.error("kafka error: %s", msg.error())
            continue
        try:
            handler(json.loads(msg.value()), msg.partition(), msg.offset())
        except Exception:
            log.exception("processing failed, offset not committed")
            consumer.seek_to(msg)
            time.sleep(retry_sleep)
            continue
        consumer.commit(message=msg, asynchronous=False)
        done += 1
    return done


class KafkaWrapper:
    def __init__(self, bootstrap=BOOTSTRAP, group=GROUP_ID, topic=TOPIC):
        from confluent_kafka import Consumer
        self.c = Consumer({"bootstrap.servers": bootstrap, "group.id": group,
                           "enable.auto.commit": False, "auto.offset.reset": "earliest"})
        self.c.subscribe([topic])

    def poll(self, t):
        return self.c.poll(t)

    def commit(self, message, asynchronous=False):
        self.c.commit(message=message, asynchronous=asynchronous)

    def seek_to(self, msg):
        from confluent_kafka import TopicPartition
        self.c.seek(TopicPartition(msg.topic(), msg.partition(), msg.offset()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from feature_store.db import get_conn
    from feature_store.online_store import OnlineStore
    from .admin import ensure_topics
    ensure_topics()
    conn, online = get_conn(), OnlineStore()
    consume_loop(KafkaWrapper(),
                 lambda rec, p, o: process(rec, conn, online, p, o))
