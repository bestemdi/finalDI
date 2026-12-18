import pickle

import joblib
import numpy as np
import pandas as pd

from monitoring import drift


def test_psi_identical_is_near_zero_and_shifted_is_large():
    x = np.random.RandomState(0).normal(size=2000)
    assert drift.psi(x, x) < 0.01
    assert drift.psi(x, x + 3) > 0.2


def test_psi_constant_reference_returns_zero():
    assert drift.psi(np.ones(100), np.arange(100.0)) == 0.0


def make_frames():
    rs = np.random.RandomState(1)
    ref = pd.DataFrame({"a": rs.normal(size=500), "b": rs.normal(size=500)})
    cur = pd.DataFrame({"a": rs.normal(size=300), "b": rs.normal(size=300) + 3})
    return ref, cur


def test_drift_report_flags_only_shifted_feature():
    ref, cur = make_frames()
    df, summ = drift.drift_report(ref, cur)
    flags = dict(zip(df.feature, df.drift))
    assert flags == {"a": False, "b": True}
    assert summ["share_drifted"] == 0.5 and summ["dataset_drift"] is True
    assert summ["n_ref"] == 500 and summ["n_cur"] == 300
    assert df.iloc[0].feature == "b"


def test_no_dataset_drift_for_same_distribution():
    ref, _ = make_frames()
    _, summ = drift.drift_report(ref, ref.sample(300, random_state=0))
    assert summ["dataset_drift"] is False


def test_make_reference_and_check(tmp_path, monkeypatch):
    ref, cur = make_frames()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(drift, "REF_PATH", str(tmp_path / "reference.joblib"))
    pkl = tmp_path / "features.pkl"
    pickle.dump({"F": ref, "FEATS": ["a", "b"]}, open(pkl, "wb"))
    drift.make_reference(str(pkl), n=100)
    assert joblib.load(drift.REF_PATH).shape == (100, 2)
    cur.to_csv(tmp_path / "cur.csv", index=False)
    drift.check(str(tmp_path / "cur.csv"))
    assert (tmp_path / "results" / "drift_summary.json").exists()
    assert (tmp_path / "results" / "drift_report.csv").exists()
