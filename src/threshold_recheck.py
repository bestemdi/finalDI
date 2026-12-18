"""Пересчёт Recall/FPR: порог по OOF-предсказаниям, правило тревоги на уровне двигателя, доверительные интервалы.
Запуск: python src/threshold_recheck.py .   (после etl_pipeline.py; результаты: results/threshold_recheck_*.csv, results/threshold_recheck.json)"""
import pickle, sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
d = pickle.load(open(f"{ROOT}/data/processed/features.pkl", "rb")); F, Ft, FEATS, rul = d["F"].copy(), d["Ft"], d["FEATS"], d["rul"]
F["g"] = F.ds * 1000 + F.unit
a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(F, groups=F.g)); A, B = F.iloc[a], F.iloc[b]
a1, a2 = next(GroupShuffleSplit(1, test_size=0.2, random_state=1).split(A, groups=A.g)); A1, A2 = A.iloc[a1], A.iloc[a2]
mk = lambda: HGB(class_weight="balanced", random_state=0, learning_rate=0.1, max_depth=3, max_iter=100)
m0 = mk().fit(A1[FEATS].values, A1.target.values); pv = m0.predict_proba(A2[FEATS].values)[:, 1]
XA, yA, gA = A[FEATS].values, A.target.values, A.g.values
oof = np.zeros(len(A))
for tr, va in GroupKFold(5).split(XA, yA, gA): oof[va] = mk().fit(XA[tr], yA[tr]).predict_proba(XA[va])[:, 1]
mf = mk().fit(XA, yA)
wts = lambda df: (1.0 / df.groupby("g").cycle.transform("count")).values   # вес 1/длина: ожидание метрик «последнего цикла» при случайной обрезке
wA, wB = wts(A), wts(B)
def pick(y, p, w=None, tgt=0.85):
    ths = np.linspace(0.01, 0.99, 99); w = np.ones(len(y)) if w is None else w
    ok = [t for t in ths if ((p >= t) * w)[y == 1].sum() / w[y == 1].sum() >= tgt]; return max(ok) if ok else 0.5
rg = np.random.RandomState(0); engs = np.unique(gA); idx = {e: np.where(gA == e)[0] for e in engs}
def boot_thr(p, w, nb=200, tgt=0.85):
    ths = np.linspace(0.01, 0.99, 99); R = np.zeros((nb, len(ths)))
    for i in range(nb):
        s = np.concatenate([idx[e] for e in rg.choice(engs, len(engs))]); pos = yA[s] == 1
        R[i] = [((p[s] >= t) * w[s])[pos].sum() / w[s][pos].sum() for t in ths]
    ok = ths[np.percentile(R, 2.5, axis=0) >= tgt]; return ok.max() if len(ok) else 0.5
thr = dict(C0=pick(A2.target.values, pv), C1=pick(yA, oof), C2=boot_thr(oof, wA), C3=pick(yA, oof, wA, 0.90), C4=pick(yA, oof, wA, 0.95))
Ft = Ft.sort_values(["ds", "unit", "cycle"]).reset_index(drop=True); Ft["g"] = Ft.ds * 1000 + Ft.unit
last = Ft.groupby(["ds", "unit"]).tail(1).merge(rul, on=["ds", "unit"], how="left").dropna(subset=["rul_true"]); yO = (last.rul_true <= 7).astype(int).values
pT = {"C0": m0.predict_proba(Ft[FEATS].values)[:, 1], "mf": mf.predict_proba(Ft[FEATS].values)[:, 1]}
pB = {"C0": m0.predict_proba(B[FEATS].values)[:, 1], "mf": mf.predict_proba(B[FEATS].values)[:, 1]}
def runlen(df, p, t):
    f = (p >= t).astype(int); x = pd.DataFrame({"g": df.g.values, "f": f}); grp = (x.f == 0).groupby(x.g).cumsum()
    return x.groupby([x.g, grp]).f.cumsum().values
def off_alarm(p, t, k):
    Ft["rl"] = runlen(Ft, p, t); l = Ft.groupby(["ds", "unit"]).tail(1).set_index(["ds", "unit"]).rl
    return l.reindex(pd.MultiIndex.from_frame(last[["ds", "unit"]])).values >= k
o = np.argsort(B.g.values * 10000 + B.cycle.values, kind="stable"); Bo = B.iloc[o]
def hold_alarm(p, t, k):
    rl = np.zeros(len(B), int); rl[o] = runlen(Bo, p[o], t); return rl >= k
def wilson(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h
rb = np.random.RandomState(1); yB = B.target.values; gB = B.g.values
def ci_off(al, nb=4000):
    n = len(al); out = []
    for _ in range(nb):
        s = rb.randint(0, n, n); y = yO[s]; x = al[s]
        if (y == 1).sum(): out.append(((x & (y == 1)).sum() / (y == 1).sum(), (x & (y == 0)).sum() / (y == 0).sum()))
    q = np.array(out); return np.percentile(q[:, 0], [2.5, 97.5]), np.percentile(q[:, 1], [2.5, 97.5])
def hold_stats(ah):
    df = pd.DataFrame(dict(g=gB, w=wB, y=yB, a=ah.astype(float))); df["tp"] = df.w * df.y * df.a; df["pos"] = df.w * df.y; df["fp"] = df.w * (1 - df.y) * df.a; df["neg"] = df.w * (1 - df.y)
    ag = df.groupby("g")[["tp", "pos", "fp", "neg"]].sum().values; s = ag.sum(0); out = []
    for _ in range(2000):
        q = ag[rb.randint(0, len(ag), len(ag))].sum(0); out.append((q[0] / q[1], q[2] / q[3]))
    q = np.array(out); return s[0] / s[1], np.percentile(q[:, 0], [2.5, 97.5]), s[2] / s[3], np.percentile(q[:, 1], [2.5, 97.5])
R1, R2 = [], []
for name, t in thr.items():
    key = "C0" if name == "C0" else "mf"
    for k in (1, 2, 3):
        ao = off_alarm(pT[key], t, k); ah = hold_alarm(pB[key], t, k)
        (r1, r2), (f1, f2) = ci_off(ao); hr, (hr1, hr2), hf, (hf1, hf2) = hold_stats(ah); w1, w2 = wilson(int(ao[yO == 1].sum()), int(yO.sum()))
        R1.append(dict(config=name, threshold=round(t, 2), k_подряд=k, official_recall=ao[yO == 1].mean(), official_tp=int(ao[yO == 1].sum()), official_recall_ci_boot=f"{r1:.2f}-{r2:.2f}",
                       official_recall_ci_wilson=f"{w1:.2f}-{w2:.2f}", official_fpr=ao[yO == 0].mean(), official_fpr_ci=f"{f1:.3f}-{f2:.3f}", official_precision=ao[yO == 1].sum() / max(ao.sum(), 1),
                       holdout_recall_w=hr, holdout_recall_ci=f"{hr1:.2f}-{hr2:.2f}", holdout_fpr_w=hf, holdout_fpr_ci=f"{hf1:.4f}-{hf2:.4f}"))
        sc = Bo.copy(); sc["rl"] = runlen(Bo, pB[key][o], t); rr = []
        for _, x in sc.groupby("g", sort=False):
            i = np.where(x.rl.values >= k)[0]; rr.append(np.nan if len(i) == 0 else x.rul.values[i[0]])
        rr = np.array(rr); fin = rr[np.isfinite(rr)]
        R2.append(dict(config=name, threshold=round(t, 2), k_подряд=k, engines=len(rr), missed=int(np.isnan(rr).sum()), on_time_rul_1_7=int(((fin >= 1) & (fin <= 7)).sum()), early_rul_gt7=int((fin > 7).sum()), median_rul_at_alarm=float(np.median(fin))))
pd.DataFrame(R1).round(4).to_csv(f"{ROOT}/results/threshold_recheck_metrics.csv", index=False)
pd.DataFrame(R2).round(4).to_csv(f"{ROOT}/results/threshold_recheck_engine_level.csv", index=False)
fpo = off_alarm(pT["C0"], thr["C0"], 1) & (yO == 0)
json.dump(dict(thresholds={k: round(float(v), 2) for k, v in thr.items()}, official_false_alarms_C0=int(fpo.sum()), official_false_alarms_with_rul_8_20=int((fpo & (last.rul_true.values <= 20)).sum()),
               official_neg_share_rul_8_20=float(((last.rul_true > 7) & (last.rul_true <= 20)).sum() / (yO == 0).sum()), holdout_neg_share_rul_8_20_weighted=float((wB * ((B.rul > 7) & (B.rul <= 20))).sum() / (wB * (yB == 0)).sum())),
          open(f"{ROOT}/results/threshold_recheck.json", "w"), indent=1)
print("done", thr)
