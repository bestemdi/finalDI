"""Перенос таблиц из SQLite (pm.db) в PostgreSQL.

Запуск (из корня проекта, контейнер postgres должен работать):
    python src/sqlite_to_postgres.py --sqlite pm.db
Подключение берётся из переменных окружения или аргументов:
    PG_HOST (localhost), PG_PORT (5432), PG_DB, PG_USER, PG_PASSWORD
Таблицы создаются в схеме layers (по умолчанию), существующие пересоздаются.
"""
import argparse, io, os, sqlite3, time
import pandas as pd
import psycopg2
from psycopg2 import sql

CHUNK = 50000


def pg_type(dtype):
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION"
    return "TEXT"


def copy_table(lite, pg, table, schema):
    cur = pg.cursor()
    total = 0
    first = True
    for df in pd.read_sql_query(f'SELECT * FROM "{table}"', lite, chunksize=CHUNK):
        if first:
            cols = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(pg_type(t)))
                    for c, t in zip(df.columns, df.dtypes)]
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {}.{}").format(sql.Identifier(schema), sql.Identifier(table)))
            cur.execute(sql.SQL("CREATE TABLE {}.{} ({})").format(
                sql.Identifier(schema), sql.Identifier(table), sql.SQL(", ").join(cols)))
            first = False
        buf = io.StringIO()
        df.to_csv(buf, index=False, header=False, na_rep="\\N")
        buf.seek(0)
        q = sql.SQL("COPY {}.{} FROM STDIN WITH (FORMAT csv, NULL '\\N')").format(
            sql.Identifier(schema), sql.Identifier(table))
        cur.copy_expert(q.as_string(pg), buf)
        total += len(df)
    pg.commit()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="pm.db")
    ap.add_argument("--schema", default="layers")
    ap.add_argument("--tables", nargs="*", help="по умолчанию все таблицы SQLite")
    a = ap.parse_args()

    lite = sqlite3.connect(a.sqlite)
    names = [r[0] for r in lite.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    if a.tables:
        names = [n for n in names if n in a.tables]

    pg = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"), port=int(os.getenv("PG_PORT", "5432")),
        dbname=os.getenv("PG_DB", "features"), user=os.getenv("PG_USER", "pm"),
        password=os.getenv("PG_PASSWORD", "pm"))
    with pg.cursor() as c:
        c.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(a.schema)))
    pg.commit()

    for t in names:
        t0 = time.time()
        n_src = lite.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
        n_dst = copy_table(lite, pg, t, a.schema)
        status = "OK" if n_src == n_dst else "MISMATCH"
        print(f"{t}: {n_src} -> {n_dst} [{status}] {time.time()-t0:.1f}s", flush=True)
    pg.close()
    lite.close()


if __name__ == "__main__":
    main()
