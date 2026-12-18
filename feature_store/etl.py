"""ETL: raw файл C-MAPSS -> raw_cycles -> признаки -> engine_features.

Запуск:  python -m feature_store.etl --ds FD001
"""
import argparse
import os

from .config import DATA_DIR
from .features import FEATURE_COLS, read_raw, compute_features


def _clean(v):
    if v is None or v != v:
        return None
    return v.item() if hasattr(v, "item") else v


def _rows(df, cols, ds):
    for rec in df[cols].itertuples(index=False):
        yield (ds,) + tuple(_clean(v) for v in rec)


def load_raw(conn, df, ds):
    from psycopg2.extras import execute_values
    cols = list(df.columns)
    sql = (f"INSERT INTO raw_cycles (ds, {', '.join(cols)}) VALUES %s "
           "ON CONFLICT (ds, unit, cycle) DO NOTHING")
    with conn.cursor() as cur:
        execute_values(cur, sql, list(_rows(df, cols, ds)), page_size=5000)
    conn.commit()


def write_features(conn, feats, ds):
    from psycopg2.extras import execute_values
    cols = ["unit", "cycle"] + FEATURE_COLS
    upd = ", ".join(f"{c}=EXCLUDED.{c}" for c in FEATURE_COLS)
    sql = (f"INSERT INTO engine_features (ds, {', '.join(cols)}) VALUES %s "
           f"ON CONFLICT (ds, unit, cycle) DO UPDATE SET {upd}, updated_at=now()")
    with conn.cursor() as cur:
        execute_values(cur, sql, list(_rows(feats, cols, ds)), page_size=5000)
    conn.commit()


def run(ds="FD001", path=None, sql_backfill=True):
    from .db import get_conn
    path = path or os.path.join(DATA_DIR, f"train_{ds}.txt")
    raw = read_raw(path)
    feats = compute_features(raw)
    conn = get_conn()
    try:
        load_raw(conn, raw, ds)
        write_features(conn, feats, ds)
        if sql_backfill:
            with conn.cursor() as cur:
                cur.execute("SELECT backfill_rolling_features(%s)", (ds,))
                n1 = cur.fetchone()[0]
                cur.execute("SELECT backfill_rul(%s)", (ds,))
                n2 = cur.fetchone()[0]
            conn.commit()
            print(f"SQL backfill: rolling={n1}, rul={n2}")
    finally:
        conn.close()
    print(f"{ds}: raw={len(raw)}, features={len(feats)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="FD001")
    ap.add_argument("--path")
    ap.add_argument("--no-sql-backfill", action="store_true")
    a = ap.parse_args()
    run(a.ds, a.path, not a.no_sql_backfill)
