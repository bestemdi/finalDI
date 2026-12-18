"""Расчёт 67 признаков по потоку «сырых» снимков датчиков.
Повторяет логику src/etl_pipeline.py: нормализация по режиму (KMeans для FD002/FD004),
скользящие среднее/СКО за 5 циклов, разность с t-5. Не зависит от FastAPI."""
from collections import defaultdict, deque
import numpy as np, pandas as pd, joblib

class FeatureBuilder:
    def __init__(self, preproc_path="models/preproc.joblib"):
        p = joblib.load(preproc_path)
        self.km, self.stats = p["km"], p["stats"]
        self.SENS, self.OPS, self.FEATS = p["SENS"], p["OPS"], p["FEATS"]
        self.hist = defaultdict(lambda: deque(maxlen=6))   # нормализованные датчики последних 6 циклов

    def condition(self, ds, ops):
        if ds in self.km:
            return int(self.km[ds].predict(pd.DataFrame([ops], columns=self.OPS))[0])
        return 0

    def update(self, ds, unit, ops, sens):
        """ops: список из 3 настроек, sens: dict имя датчика -> значение. Возвращает вектор из 67 признаков."""
        cond = self.condition(ds, ops)
        mu, sd = self.stats[(ds, cond)]
        x = (np.array([sens[s] for s in self.SENS], float) - mu[self.SENS].values) / sd[self.SENS].values
        h = self.hist[(ds, unit)]; h.append(x)
        H = np.array(h); w = H[-5:]
        m5 = w.mean(0)
        sd5 = w.std(0, ddof=1) if len(w) > 1 else np.zeros_like(x)
        d5 = x - H[0] if len(H) == 6 else np.zeros_like(x)
        by = {}
        for i, s in enumerate(self.SENS):
            by[s] = x[i]; by[s + "_m5"] = m5[i]; by[s + "_sd5"] = sd5[i]; by[s + "_d5"] = d5[i]
        by.update(dict(zip(self.OPS, ops)))
        return np.array([by[f] for f in self.FEATS], float)

    def reset(self, ds, unit):
        self.hist.pop((ds, unit), None)
