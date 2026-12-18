"""Online feature store на Redis: материализация из PostgreSQL и Python API чтения."""

KEY = "features:{ds}:{unit}"


class OnlineStore:
    def __init__(self, client=None, ttl=None):
        if client is None:
            import redis
            from .config import REDIS_HOST, REDIS_PORT
            client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        self.r = client
        self.ttl = ttl

    def put(self, ds, unit, features):
        key = KEY.format(ds=ds, unit=unit)
        payload = {k: ("" if v is None else str(v)) for k, v in features.items()}
        self.r.hset(key, mapping=payload)
        if self.ttl:
            self.r.expire(key, self.ttl)

    def get(self, ds, unit):
        data = self.r.hgetall(KEY.format(ds=ds, unit=unit))
        if not data:
            return None
        out = {}
        for k, v in data.items():
            try:
                out[k] = float(v) if v != "" else None
            except ValueError:
                out[k] = v
        return out

    def get_many(self, ds, units):
        return {u: self.get(ds, u) for u in units}
