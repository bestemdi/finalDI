import joblib
import numpy as np
import pandas as pd
import pytest

from app.features import FeatureBuilder

SENS = ["s2", "s3", "s4"]
OPS = ["op1", "op2", "op3"]
FEATS = [f"{s}{suf}" for s in SENS for suf in ("", "_m5", "_sd5", "_d5")] + OPS


class FakeKM:
    def predict(self, df):
        return np.array([1])


def make_preproc(with_km=False):
    mu0 = pd.Series({"s2": 10.0, "s3": 20.0, "s4": 30.0})
    sd0 = pd.Series({"s2": 2.0, "s3": 4.0, "s4": 5.0})
    stats = {(1, 0): (mu0, sd0), (2, 1): (mu0 + 1, sd0 * 2)}
    return {"km": {2: FakeKM()} if with_km else {}, "stats": stats, "SENS": SENS, "OPS": OPS, "FEATS": FEATS}


@pytest.fixture
def fb(monkeypatch):
    monkeypatch.setattr(joblib, "load", lambda path: make_preproc(with_km=True))
    return FeatureBuilder("preproc.joblib")


def snap(v):
    return {"s2": 10.0 + 2 * v, "s3": 20.0 + 4 * v, "s4": 30.0 + 5 * v}


def col(vec, name):
    return vec[FEATS.index(name)]


def test_first_cycle_vector(fb):
    v = fb.update(1, 1, [0.1, 0.2, 100.0], snap(1.0))
    assert v.shape == (len(FEATS),)
    assert col(v, "s2") == pytest.approx(1.0) and col(v, "s2_m5") == pytest.approx(1.0)
    assert col(v, "s2_sd5") == 0 and col(v, "s2_d5") == 0
    assert list(v[-3:]) == [0.1, 0.2, 100.0]
    assert not np.isnan(v).any()


def test_rolling_mean_std_and_diff(fb):
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    out = [fb.update(1, 1, [0, 0, 0], snap(v)) for v in vals]
    assert col(out[2], "s3_m5") == pytest.approx(np.mean(vals[:3]))
    assert col(out[2], "s3_sd5") == pytest.approx(np.std(vals[:3], ddof=1))
    assert col(out[4], "s3_d5") == 0
    assert col(out[5], "s3_m5") == pytest.approx(np.mean(vals[1:6]))
    assert col(out[5], "s3_d5") == pytest.approx(6.0 - 1.0)


def test_units_are_independent(fb):
    fb.update(1, 1, [0, 0, 0], snap(1.0))
    fb.update(1, 1, [0, 0, 0], snap(3.0))
    v = fb.update(1, 2, [0, 0, 0], snap(5.0))
    assert col(v, "s2_m5") == pytest.approx(5.0)


def test_reset_clears_history(fb):
    fb.update(1, 1, [0, 0, 0], snap(1.0))
    fb.reset(1, 1)
    assert (1, 1) not in fb.hist
    v = fb.update(1, 1, [0, 0, 0], snap(4.0))
    assert col(v, "s2_m5") == pytest.approx(4.0)
    fb.reset(1, 99)


def test_operating_condition_uses_kmeans_stats(fb):
    assert fb.condition(1, [0, 0, 0]) == 0
    assert fb.condition(2, [0, 0, 0]) == 1
    v = fb.update(2, 1, [0, 0, 0], {"s2": 11.0, "s3": 21.0, "s4": 31.0})
    assert col(v, "s2") == pytest.approx(0.0)


def test_missing_sensor_raises(fb):
    with pytest.raises(KeyError):
        fb.update(1, 1, [0, 0, 0], {"s2": 1.0})
