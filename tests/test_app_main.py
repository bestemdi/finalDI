"""Тесты обработчиков FastAPI. Модель и препроцессор подменяются заглушками: файлы models/ не нужны."""
import csv
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as m

SENS = ["s2", "s3", "s4"]
OPS = ["op1", "op2", "op3"]
FEATS = [f"{s}{suf}" for s in SENS for suf in ("", "_m5", "_sd5", "_d5")] + OPS


class FakeModel:
    def predict_proba(self, X):
        p = 0.9 if X[0, 0] > 1 else 0.1
        return np.array([[1 - p, p]])


def make_files():
    mu = pd.Series({"s2": 0.0, "s3": 0.0, "s4": 0.0})
    sd = pd.Series({"s2": 1.0, "s3": 1.0, "s4": 1.0})
    preproc = {"km": {}, "stats": {(1, 0): (mu, sd)}, "SENS": SENS, "OPS": OPS, "FEATS": FEATS}
    bundle = {"model": FakeModel(), "threshold": 0.5, "horizon": 7, "feats": FEATS}
    ref = pd.DataFrame(np.random.RandomState(0).normal(size=(300, len(FEATS))), columns=FEATS)
    return {"model": bundle, "preproc": preproc, "reference": ref}


@pytest.fixture
def make_client(monkeypatch, tmp_path):
    files = make_files()

    def fake_load(path):
        for key, obj in files.items():
            if key in os.path.basename(str(path)):
                return obj
        raise FileNotFoundError(path)

    monkeypatch.setattr(joblib, "load", fake_load)
    monkeypatch.setattr(m, "MODEL_PATH", "model.joblib")
    monkeypatch.setattr(m, "PREPROC_PATH", "preproc.joblib")
    monkeypatch.setattr(m, "LOG_PATH", str(tmp_path / "logs" / "predictions.csv"))
    opened = []

    def factory(with_ref=True):
        ref_file = tmp_path / "reference.joblib"
        if with_ref:
            ref_file.write_text("x")
        monkeypatch.setattr(m, "REF_PATH", str(ref_file))
        c = TestClient(m.app)
        c.__enter__()
        opened.append(c)
        return c

    yield factory
    for c in opened:
        c.__exit__(None, None, None)


def body(cycle=1, v=1.0, **kw):
    b = {"ds": 1, "unit": 1, "cycle": cycle, "op_settings": [0.1, 0.2, 100.0],
         "sensors": {"s2": v, "s3": v, "s4": v}}
    b.update(kw)
    return b


def test_health(make_client):
    r = make_client().get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["features"] == len(FEATS) and j["drift_reference"] is True


def test_health_without_reference(make_client):
    assert make_client(with_ref=False).get("/health").json()["drift_reference"] is False


def test_predict_raw_sequence_returns_probability(make_client):
    c = make_client()
    assert c.post("/reset/1/1").status_code == 200
    for cycle, v, alert in [(1, 0.5, False), (2, 2.0, True), (3, 3.0, True)]:
        r = c.post("/predict_raw", json=body(cycle, v))
        assert r.status_code == 200
        j = r.json()
        assert 0 <= j["probability"] <= 1 and j["alert"] is alert
        assert j["unit"] == 1 and j["horizon_cycles"] == 7 and j["threshold"] == 0.5


def test_predict_raw_writes_log(make_client):
    c = make_client()
    c.post("/predict_raw", json=body(1, 0.5))
    c.post("/predict_raw", json=body(2, 2.0))
    rows = list(csv.reader(open(m.LOG_PATH)))
    assert rows[0] == ["ts", "ds", "unit", "cycle", "probability", "alert"]
    assert len(rows) == 3 and rows[2][3] == "2" and rows[2][5] == "1"


@pytest.mark.parametrize("patch", [
    {"ds": 5}, {"ds": 0}, {"cycle": 0}, {"op_settings": [1.0, 2.0]}, {"sensors": "x"},
])
def test_predict_raw_validation_errors(make_client, patch):
    assert make_client().post("/predict_raw", json=body(**patch)).status_code == 422


def test_predict_raw_missing_sensor_gives_422(make_client):
    b = body()
    del b["sensors"]["s4"]
    assert make_client().post("/predict_raw", json=b).status_code == 422


def test_predict_raw_internal_error_gives_500(make_client, monkeypatch):
    c = make_client()

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(m.S["fb"], "update", boom)
    r = c.post("/predict_raw", json=body())
    assert r.status_code == 500 and "boom" in r.text


def test_predict_ready_features(make_client):
    c = make_client()
    feats = {f: 2.0 for f in FEATS}
    r = c.post("/predict", json={"unit": 3, "features": feats})
    assert r.status_code == 200 and r.json()["alert"] is True and r.json()["unit"] == 3


def test_predict_missing_features_gives_422(make_client):
    r = make_client().post("/predict", json={"unit": 1, "features": {"s2": 1.0}})
    assert r.status_code == 422
    assert make_client().post("/predict", json={}).status_code == 422


def test_reset_clears_history(make_client):
    c = make_client()
    c.post("/predict_raw", json=body(1, 1.0))
    assert (1, 1) in m.S["fb"].hist
    r = c.post("/reset/1/1")
    assert r.status_code == 200 and (1, 1) not in m.S["fb"].hist


def test_drift_not_enough_data(make_client):
    c = make_client()
    c.post("/predict_raw", json=body(1, 1.0))
    j = c.get("/drift").json()
    assert j["rows"] == 1 and j["need"] == m.DRIFT_MIN_ROWS


def test_drift_without_reference_gives_404(make_client):
    assert make_client(with_ref=False).get("/drift").status_code == 404


def test_drift_report_when_enough_data(make_client, monkeypatch):
    monkeypatch.setattr(m, "DRIFT_MIN_ROWS", 5)
    c = make_client()
    for i in range(6):
        c.post("/predict_raw", json=body(i + 1, 5.0 + i))
    r = c.get("/drift")
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["summary"]["share_drifted"] <= 1
    assert len(j["top_features"]) == 10 and "feature" in j["top_features"][0]


def test_metrics_exposed(make_client):
    c = make_client()
    c.post("/predict_raw", json=body())
    r = c.get("/metrics")
    assert r.status_code == 200 and "predict_requests_total" in r.text
