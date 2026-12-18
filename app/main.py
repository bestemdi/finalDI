"""FastAPI-сервис предсказания отказа двигателя в горизонте 7 циклов.
Запуск из корня проекта:  uvicorn app.main:app --reload
Документация: http://127.0.0.1:8000/docs   Метрики: http://127.0.0.1:8000/metrics"""
import os, time, csv, joblib, numpy as np, pandas as pd
from collections import deque
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app
from app.features import FeatureBuilder

MODEL_PATH = os.getenv("MODEL_PATH", "models/final_model.joblib")
PREPROC_PATH = os.getenv("PREPROC_PATH", "models/preproc.joblib")
REF_PATH = os.getenv("REF_PATH", "models/reference.joblib")
LOG_PATH = os.getenv("LOG_PATH", "logs/predictions.csv")
DRIFT_MIN_ROWS = int(os.getenv("DRIFT_MIN_ROWS", "200"))

REQS = Counter("predict_requests_total", "Запросы к /predict*")
ALERTS = Counter("predict_alerts_total", "Предупреждения (вероятность >= порога)")
ERRS = Counter("predict_errors_total", "Ошибки обработки")
LAT = Histogram("predict_latency_seconds", "Время расчёта признаков и инференса",
                buckets=(.001, .002, .005, .01, .025, .05, .1, .25))
PROB = Histogram("predict_probability", "Распределение вероятностей", buckets=[i / 10 for i in range(11)])
DRIFT_SHARE = Gauge("feature_drift_share", "Доля признаков с дрейфом (по последним запросам)")

S = {}

@asynccontextmanager
async def lifespan(app):
    b = joblib.load(MODEL_PATH)
    S.update(model=b["model"], threshold=float(b["threshold"]), horizon=int(b["horizon"]), feats=b["feats"],
             fb=FeatureBuilder(PREPROC_PATH), window=deque(maxlen=1000),
             ref=joblib.load(REF_PATH) if os.path.exists(REF_PATH) else None)
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    if not os.path.exists(LOG_PATH):
        csv.writer(open(LOG_PATH, "w", newline="")).writerow(["ts", "ds", "unit", "cycle", "probability", "alert"])
    yield

app = FastAPI(title="C-MAPSS: предсказание отказа за 7 циклов", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())

class Snapshot(BaseModel):
    ds: int = Field(1, ge=1, le=4, description="Поднабор FD001..FD004")
    unit: int = Field(..., description="Номер двигателя")
    cycle: int = Field(..., ge=1, description="Номер цикла (полёта); только для журнала, моделью не используется")
    op_settings: list[float] = Field(..., min_length=3, max_length=3)
    sensors: dict[str, float] = Field(..., description="Датчики по именам из docs/data_dictionary.csv (кроме постоянных)")

class Ready(BaseModel):
    unit: int
    features: dict[str, float]

def _finish(x, ds, unit, cycle, t0):
    p = float(S["model"].predict_proba(x.reshape(1, -1))[0, 1])
    LAT.observe(time.perf_counter() - t0); REQS.inc(); PROB.observe(p)
    alert = p >= S["threshold"]
    if alert: ALERTS.inc()
    S["window"].append(x)
    csv.writer(open(LOG_PATH, "a", newline="")).writerow([time.time(), ds, unit, cycle, round(p, 5), int(alert)])
    return dict(unit=unit, probability=p, alert=alert, threshold=S["threshold"], horizon_cycles=S["horizon"])

@app.get("/health")
def health():
    return dict(status="ok", features=len(S["feats"]), threshold=S["threshold"], drift_reference=S["ref"] is not None)

@app.post("/predict_raw")
def predict_raw(s: Snapshot):
    """Снимок датчиков одного цикла; сервис хранит историю двигателя и сам считает признаки."""
    t0 = time.perf_counter()
    fb = S["fb"]
    miss = [n for n in fb.SENS if n not in s.sensors]
    if miss: ERRS.inc(); raise HTTPException(422, f"нет датчиков: {miss}")
    try:
        x = fb.update(s.ds, s.unit, s.op_settings, s.sensors)
    except Exception as e:
        ERRS.inc(); raise HTTPException(500, str(e))
    return _finish(x, s.ds, s.unit, s.cycle, t0)

@app.post("/predict")
def predict(r: Ready):
    """Готовые 67 признаков (если расчёт выполняется снаружи)."""
    t0 = time.perf_counter()
    miss = [f for f in S["feats"] if f not in r.features]
    if miss: ERRS.inc(); raise HTTPException(422, f"нет признаков: {miss[:5]}...")
    x = np.array([r.features[f] for f in S["feats"]], float)
    return _finish(x, 0, r.unit, 0, t0)

@app.post("/reset/{ds}/{unit}")
def reset(ds: int, unit: int):
    S["fb"].reset(ds, unit); return dict(status="history cleared")

@app.get("/drift")
def drift():
    """Дрейф по последним запросам относительно эталона models/reference.joblib."""
    from monitoring.drift import drift_report
    if S["ref"] is None: raise HTTPException(404, "нет models/reference.joblib: python monitoring/drift.py make-reference ...")
    if len(S["window"]) < DRIFT_MIN_ROWS: return dict(status="мало данных", rows=len(S["window"]), need=DRIFT_MIN_ROWS)
    cur = pd.DataFrame(list(S["window"]), columns=S["feats"])
    df, summ = drift_report(S["ref"][S["feats"]], cur)
    DRIFT_SHARE.set(summ["share_drifted"])
    return dict(summary=summ, top_features=df.head(10).to_dict("records"))
