import pytest

fakeredis = pytest.importorskip("fakeredis")

from feature_store.online_store import OnlineStore


def test_put_get_roundtrip():
    s = OnlineStore(client=fakeredis.FakeRedis(decode_responses=True))
    s.put("FD001", 1, {"s2_roll5": 642.5, "rul": 10, "note": None})
    got = s.get("FD001", 1)
    assert got["s2_roll5"] == 642.5 and got["rul"] == 10.0 and got["note"] is None


def test_missing_returns_none():
    s = OnlineStore(client=fakeredis.FakeRedis(decode_responses=True))
    assert s.get("FD001", 99) is None


def test_get_many_and_ttl():
    r = fakeredis.FakeRedis(decode_responses=True)
    s = OnlineStore(client=r, ttl=60)
    s.put("FD001", 1, {"a": 1})
    s.put("FD001", 2, {"a": 2})
    assert s.get_many("FD001", [1, 2])[2]["a"] == 2.0
    assert 0 < r.ttl("features:FD001:1") <= 60
