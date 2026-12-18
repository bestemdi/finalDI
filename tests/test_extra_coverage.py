import sys
import types

import pandas as pd
import pytest

from feature_store import etl, materialize, scrape, online_store, db
from feature_store.features import RAW_COLS, compute_features
from streaming import admin, consumer, producer


class Cur:
    def __init__(self, conn): self.c = conn
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, sql, params=None): self.c.executed.append((sql, params))
    def fetchone(self): return [5]
    def fetchall(self): return self.c.rows
    @property
    def description(self): return [(n,) for n in self.c.cols]


class Conn:
    def __init__(self, rows=None, cols=None):
        self.executed, self.rows, self.cols, self.commits, self.closed = [], rows or [], cols or [], 0, False
    def cursor(self): return Cur(self)
    def commit(self): self.commits += 1
    def close(self): self.closed = True


def small_df():
    rows = [[u, c, 0.1, 0.2, 100.0] + [float(c + i) for i in range(21)] for u in (1, 2) for c in (1, 2, 3)]
    return pd.DataFrame(rows, columns=RAW_COLS)


@pytest.fixture
def capture(monkeypatch):
    import psycopg2.extras
    got = {}

    def fake(cur, sql, rows, page_size=100):
        got["sql"], got["rows"] = sql, rows

    monkeypatch.setattr(psycopg2.extras, "execute_values", fake)
    return got


def test_load_raw_inserts_rows_with_dataset_prefix(capture):
    df = small_df()
    df.loc[0, "s1"] = float("nan")
    conn = Conn()
    etl.load_raw(conn, df, "FD001")
    assert "ON CONFLICT" in capture["sql"] and len(capture["rows"]) == 6
    assert capture["rows"][0][0] == "FD001" and None in capture["rows"][0]
    assert conn.commits == 1


def test_write_features_upsert(capture):
    conn = Conn()
    etl.write_features(conn, compute_features(small_df()), "FD001")
    assert "DO UPDATE" in capture["sql"] and len(capture["rows"]) == 6


def test_run_etl_pipeline(capture, monkeypatch):
    conn = Conn()
    monkeypatch.setattr(db, "get_conn", lambda: conn)
    monkeypatch.setattr(etl, "read_raw", lambda p: small_df())
    etl.run("FD001", "x.txt", sql_backfill=True)
    assert conn.closed and any("backfill_rolling_features" in s for s, _ in conn.executed)
    assert any("backfill_rul" in s for s, _ in conn.executed)
    conn2 = Conn()
    monkeypatch.setattr(db, "get_conn", lambda: conn2)
    etl.run("FD001", "x.txt", sql_backfill=False)
    assert not any("backfill" in s for s, _ in conn2.executed)


def test_get_conn_uses_config(monkeypatch):
    import psycopg2
    seen = {}
    monkeypatch.setattr(psycopg2, "connect", lambda **kw: seen.update(kw) or "conn")
    assert db.get_conn() == "conn" and seen["dbname"] == db.PG["dbname"]


class FakeStore:
    def __init__(self): self.data = {}
    def put(self, ds, unit, f): self.data[(ds, unit)] = f


def test_materialize_writes_latest_rows():
    cols = ["unit", "cycle", "s2_roll5", "rul"]
    conn = Conn(rows=[(1, 10, 1.5, 3), (2, 7, 2.5, 0)], cols=cols)
    store = FakeStore()
    assert materialize.materialize(conn, store, "FD001") == 2
    assert "unit" not in store.data[("FD001", 1)] and store.data[("FD001", 2)]["rul"] == 0


class Resp:
    text = "<h1>T</h1><div class='mw-parser-output'><p>" + "x" * 100 + "</p></div>"
    def raise_for_status(self): pass


def test_scrape_and_save(monkeypatch):
    monkeypatch.setattr(scrape.requests, "get", lambda *a, **k: Resp())
    pages = scrape.scrape(["u1", "u2"])
    assert len(pages) == 2 and pages[0][1] == "T"
    conn = Conn()
    scrape.save(conn, pages)
    assert len(conn.executed) == 21 + 2 and conn.commits == 1


def test_parse_page_without_heading():
    assert scrape.parse_page("<html></html>") == ("", "")


def test_online_store_default_client_and_text_value(monkeypatch):
    fake = types.ModuleType("redis")

    class R:
        def __init__(self, **kw): self.kw, self.h = kw, {}
        def hset(self, key, mapping): self.h[key] = dict(mapping)
        def hgetall(self, key): return self.h.get(key, {})
        def expire(self, *a): pass

    fake.Redis = R
    monkeypatch.setitem(sys.modules, "redis", fake)
    s = online_store.OnlineStore()
    s.put("FD001", 1, {"name": "abc", "x": 1})
    assert s.get("FD001", 1) == {"name": "abc", "x": 1.0}


def test_fetch_rows_builds_query():
    conn = Conn(rows=[(1, 1)])
    assert list(producer.fetch_rows(conn, "FD001", units=[1, 2], limit=5)) == [(1, 1)]
    sql, params = conn.executed[0]
    assert "ANY" in sql and "LIMIT 5" in sql and params == ["FD001", [1, 2]]
    conn2 = Conn()
    list(producer.fetch_rows(conn2, "FD001"))
    assert "ANY" not in conn2.executed[0][0]


def fake_kafka(monkeypatch):
    k = types.ModuleType("confluent_kafka")

    class P:
        def __init__(self, conf): self.conf = conf
    class C:
        def __init__(self, conf): self.conf, self.sub, self.seeked, self.committed = conf, None, None, None
        def subscribe(self, t): self.sub = t
        def poll(self, t): return "m"
        def commit(self, message=None, asynchronous=False): self.committed = (message, asynchronous)
        def seek(self, tp): self.seeked = tp
    class TP:
        def __init__(self, t, p, o): self.t, self.p, self.o = t, p, o

    k.Producer, k.Consumer, k.TopicPartition = P, C, TP
    a = types.ModuleType("confluent_kafka.admin")

    class Fut:
        def result(self): return None
    class Admin:
        def __init__(self, conf): pass
        def list_topics(self, timeout=0):
            return types.SimpleNamespace(topics={"engine.cycles": 1})
        def create_topics(self, new): return {n.name: Fut() for n in new}
    class NT:
        def __init__(self, name, num_partitions, replication_factor): self.name = name
    a.AdminClient, a.NewTopic = Admin, NT
    monkeypatch.setitem(sys.modules, "confluent_kafka", k)
    monkeypatch.setitem(sys.modules, "confluent_kafka.admin", a)


def test_make_producer_config(monkeypatch):
    fake_kafka(monkeypatch)
    p = producer.make_producer("h:1")
    assert p.conf["acks"] == "all" and p.conf["enable.idempotence"] is True


def test_ensure_topics_creates_missing(monkeypatch, capsys):
    fake_kafka(monkeypatch)
    admin.ensure_topics("h:1")
    assert "engine.cycles.dlq" in capsys.readouterr().out


def test_kafka_wrapper(monkeypatch):
    fake_kafka(monkeypatch)
    w = consumer.KafkaWrapper("h:1", "g", "t")
    assert w.c.conf["enable.auto.commit"] is False and w.c.sub == ["t"]
    assert w.poll(1) == "m"
    w.commit("msg")
    assert w.c.committed == ("msg", False)
    msg = types.SimpleNamespace(topic=lambda: "t", partition=lambda: 2, offset=lambda: 9)
    w.seek_to(msg)
    assert (w.c.seeked.p, w.c.seeked.o) == (2, 9)


def test_predict_calls_api(monkeypatch):
    import requests
    rec = {"ds": "FD001", "unit": 1, "cycle": 1, "op1": 0, "op2": 0, "op3": 100}
    rec.update({f"s{i}": float(i) for i in range(1, 22)})
    assert consumer.predict(rec, api_url="") is None

    class R:
        def raise_for_status(self): pass
        def json(self): return {"probability": 0.5}

    seen = {}
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: seen.update(url=url, body=json) or R())
    assert consumer.predict(rec, api_url="http://api") == 0.5
    assert seen["url"].endswith("/predict_raw") and seen["body"]["ds"] == 1
    assert seen["body"]["sensors"]["T24"] == 2.0 and seen["body"]["sensors"]["W32"] == 21.0 and len(seen["body"]["sensors"]) == 16
