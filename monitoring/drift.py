"""Контроль дрейфа входных признаков: KS-тест и PSI относительно эталонной выборки.

Использование:
  python monitoring/drift.py make-reference data/processed/features.pkl   # один раз после ETL
  python monitoring/drift.py check logs/features_log.csv                   # проверка текущего окна
Зависимости: numpy, pandas, scipy, joblib (без Evidently)."""
import sys, json, joblib, pickle, numpy as np, pandas as pd
from scipy.stats import ks_2samp

REF_PATH = "models/reference.joblib"
KS_STAT_MIN, PSI_MIN, SHARE_ALERT = 0.2, 0.2, 0.5   # признак дрейфует, если KS>=0.2 и p<0.01, либо PSI>=0.2

def psi(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref); b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))

def drift_report(ref: pd.DataFrame, cur: pd.DataFrame, alpha=0.01):
    rows = []
    for c in ref.columns:
        k = ks_2samp(ref[c], cur[c]); p = psi(ref[c].values, cur[c].values)
        rows.append(dict(feature=c, ks=float(k.statistic), p_value=float(k.pvalue), psi=p,
                         drift=bool((k.pvalue < alpha and k.statistic >= KS_STAT_MIN) or p >= PSI_MIN)))
    df = pd.DataFrame(rows).sort_values("ks", ascending=False)
    share = float(df.drift.mean())
    return df, dict(share_drifted=share, dataset_drift=share >= SHARE_ALERT, n_ref=len(ref), n_cur=len(cur))

def make_reference(features_pkl, n=5000, seed=0):
    d = pickle.load(open(features_pkl, "rb"))
    ref = d["F"][d["FEATS"]].sample(n, random_state=seed).reset_index(drop=True)
    joblib.dump(ref, REF_PATH); print("эталон сохранён:", REF_PATH, ref.shape)

def check(cur_csv):
    ref = joblib.load(REF_PATH); cur = pd.read_csv(cur_csv)[list(ref.columns)]
    df, summ = drift_report(ref, cur)
    df.to_csv("results/drift_report.csv", index=False); json.dump(summ, open("results/drift_summary.json", "w"), indent=1)
    print(summ); print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("make-reference", "check"): sys.exit(__doc__)
    (make_reference if sys.argv[1] == "make-reference" else check)(sys.argv[2])
