import json

from streaming.consumer import consume_loop, process
from streaming.producer import build_message, send_all, route_key


class Msg:
    def __init__(self, off, value, err=None):
        self._o, self._v, self._e = off, json.dumps(value), err

    def value(self): return self._v
    def key(self): return b"k"
    def offset(self): return self._o
    def partition(self): return 0
    def error(self): return self._e


class FakeConsumer:
    def __init__(self, msgs):
        self.msgs, self.commits, self.seeks, self.stop = list(msgs), [], [], False

    def poll(self, t):
        return self.msgs.pop(0) if self.msgs else None

    def commit(self, message, asynchronous=False):
        self.commits.append(message.offset())

    def seek_to(self, msg):
        self.seeks.append(msg.offset())
        if not self.stop:
            self.msgs.insert(0, msg)


def test_commit_only_after_success_and_retry_on_failure():
    calls = {"n": 0}

    def handler(rec, p, o):
        if o == 1 and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("db down")

    c = FakeConsumer([Msg(0, {"a": 1}), Msg(1, {"a": 2}), Msg(2, {"a": 3})])
    done = consume_loop(c, handler, max_messages=3, retry_sleep=0)
    assert c.seeks == [1]
    assert c.commits == [0, 1, 2]
    assert done == 3


def test_failed_message_is_not_committed():
    c = FakeConsumer([Msg(0, {"a": 1})])

    def handler(rec, p, o):
        c.stop = True
        raise RuntimeError("fail")

    consume_loop(c, handler, max_messages=1, retry_sleep=0)
    assert c.commits == [] and c.seeks == [0]


def test_kafka_error_message_skipped():
    c = FakeConsumer([Msg(0, {}, err="boom"), Msg(1, {"a": 1})])
    assert consume_loop(c, lambda *a: None, max_messages=1, retry_sleep=0) == 1
    assert c.commits == [1]


class FakeCursor:
    def __init__(self, log): self.log = log
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, sql, params): self.log.append(params)


class FakeConn:
    def __init__(self): self.log, self.commits = [], 0
    def cursor(self): return FakeCursor(self.log)
    def commit(self): self.commits += 1


class FakeOnline:
    def __init__(self): self.data = {}
    def put(self, ds, unit, f): self.data[(ds, unit)] = f


def test_process_writes_db_and_online_store():
    conn, online = FakeConn(), FakeOnline()
    rec = {"ds": "FD001", "unit": 1, "cycle": 5}
    process(rec, conn, online, partition=2, offset=7, predictor=lambda r: 0.97)
    assert conn.commits == 1
    assert conn.log[0] == ("FD001", 1, 5, 0.97, True, 2, 7)
    assert online.data[("FD001", 1)]["last_cycle"] == 5


def test_process_without_api_gives_null_probability():
    conn = FakeConn()
    process({"ds": "FD001", "unit": 1, "cycle": 1}, conn, None, predictor=lambda r: None)
    assert conn.log[0][3] is None and conn.log[0][4] is None


def test_routing_key_and_message():
    assert route_key("FD001", 3) == "FD001:3"
    row = (3, 1, 0.1, 0.2, 100.0) + tuple(float(i) for i in range(21))
    key, val = build_message("FD001", row)
    d = json.loads(val)
    assert key == "FD001:3" and d["unit"] == 3 and d["s21"] == 20.0


class FakeProducer:
    def __init__(self, fail=False, full_first=False):
        self.sent, self.fail, self.full = [], fail, full_first
        self.cbs = []

    def produce(self, topic, key=None, value=None, on_delivery=None):
        if self.full:
            self.full = False
            raise BufferError
        self.sent.append(topic)
        if on_delivery:
            self.cbs.append((on_delivery, key, value))

    def poll(self, t=0):
        pass

    def flush(self):
        class M:
            def __init__(s, k, v): s._k, s._v = k, v
            def key(s): return s._k
            def value(s): return s._v
        for cb, k, v in list(self.cbs):
            cb("ERR" if self.fail else None, M(k, v))


def test_send_all_success_and_buffer_retry():
    p = FakeProducer(full_first=True)
    st = send_all(p, [("k", "v")] * 3)
    assert st == {"delivered": 3, "failed": 0}


def test_failed_delivery_goes_to_dlq():
    p = FakeProducer(fail=True)
    st = send_all(p, [("k", "v")] * 2, topic="t", dlq="dlq")
    assert st["failed"] == 2 and p.sent.count("dlq") == 2
