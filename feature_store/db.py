from .config import PG


def get_conn():
    import psycopg2
    return psycopg2.connect(**PG)
