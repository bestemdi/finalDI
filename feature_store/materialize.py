"""Материализация: последние признаки каждого двигателя PostgreSQL -> Redis.

Запуск:  python -m feature_store.materialize --ds FD001
"""
import argparse

from .features import FEATURE_COLS
from .online_store import OnlineStore

SQL = ("SELECT DISTINCT ON (unit) unit, cycle, " + ", ".join(FEATURE_COLS) +
       " FROM engine_features WHERE ds=%s ORDER BY unit, cycle DESC")


def materialize(conn, store, ds):
    n = 0
    with conn.cursor() as cur:
        cur.execute(SQL, (ds,))
        cols = [d[0] for d in cur.description]
        for row in cur.fetchall():
            rec = dict(zip(cols, row))
            unit = rec.pop("unit")
            store.put(ds, unit, rec)
            n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="FD001")
    a = ap.parse_args()
    from .db import get_conn
    c = get_conn()
    try:
        print("materialized units:", materialize(c, OnlineStore(), a.ds))
    finally:
        c.close()
