import numpy as np, pandas as pd
from monitoring.drift import drift_report

def test_no_drift_on_same_distribution():
    r = np.random.RandomState(0)
    ref = pd.DataFrame(r.normal(size=(3000, 5)), columns=list("abcde"))
    cur = pd.DataFrame(r.normal(size=(1000, 5)), columns=list("abcde"))
    assert drift_report(ref, cur)[1]["share_drifted"] == 0

def test_drift_detected_on_shift():
    r = np.random.RandomState(0)
    ref = pd.DataFrame(r.normal(size=(3000, 5)), columns=list("abcde"))
    cur = pd.DataFrame(r.normal(1.0, 1, size=(1000, 5)), columns=list("abcde"))
    assert drift_report(ref, cur)[1]["dataset_drift"]
