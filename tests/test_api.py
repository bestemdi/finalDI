"""Smoke-тесты REST API. Укажите путь к приложению FastAPI:  set API_APP=app.main:app"""
import importlib
import os

import pytest

target = os.getenv("API_APP", "app.main:app")
mod_name, _, attr = target.partition(":")
try:
    app = getattr(importlib.import_module(mod_name), attr)
except Exception:
    pytest.skip(f"API app {target} not importable", allow_module_level=True)

from fastapi.testclient import TestClient

client = TestClient(app)


def test_metrics_endpoint():
    assert client.get("/metrics").status_code == 200


def test_predict_requires_features():
    assert client.post("/predict", json={}).status_code == 422


def test_predict_raw_validates_body():
    assert client.post("/predict_raw", json={"ds": "FD001"}).status_code == 422
