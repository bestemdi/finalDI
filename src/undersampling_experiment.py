"""Отдельный блок: undersampling отрицательного класса как вариант обучения.
Сравнение вариантов на тех же двигателях, что и в train_experiments.py (random_state 42 / 1).
A: class_weight=balanced, все данные (текущий вариант)   B: без весов, все данные
C: undersampling 1:1   D: 1:5   E: 1:10  (отрицательных на один положительный; все положительные сохраняются)
Порог выбирается на валидации (Recall >= 0.85 как указано в исходном задании), как в основном конвейере."""
import pickle, json, time, sys, warnings, joblib, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import *
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
d = pickle.load(open(f"{OUT}/data/processed/features.pkl", "rb")); F, FEATS = d["F"], d["FEATS"]; F["g"] = F.ds * 1000 + F.unit
a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(F, groups=F.g)); A, B = F.iloc[a], F.iloc[b]
a1, a2 = next(GroupShuffleSplit(1, test_size=0.2, random_state=1).split(A, groups=A.g)); A1, A2 = A.iloc[a1], A.iloc[a2]
XA1, yA1, XA2, yA2, XB, yB = A1[FEATS].values, A1.target.values, A2[FEATS].values, A2.target.values, B[FEATS].values, B.target.values
def metr(y, p, th):
    pr = (p >= th).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), precision=tp / max(tp + fp, 1), f1=f1_score(y, pr), pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), threshold=float(th))
def pick_thr(y, p):
    ok = [t for t in np.linspace(0.01, 0.99, 99) if ((p >= t)[y == 1]).mean() >= 0.85]
    return max(ok) if ok else 0.5
def make(name, cw):
    if name == "LogReg": return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, class_weight="balanced" if cw else None))
    if name == "HistGB": return HistGradientBoostingClassifier(learning_rate=0.1, max_depth=3, max_iter=100, class_weight="balanced" if cw else None, random_state=0)
    return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=10, n_jobs=2, class_weight="balanced_subsample" if cw else None, random_state=0)
VAR = {"A: class_weight, все данные": (True, None), "B: без весов, все данные": (False, None), "C: undersampling 1:1": (False, 1), "D: undersampling 1:5": (False, 5), "E: undersampling 1:10": (False, 10)}
PLAN = {"LogReg": list(VAR), "HistGB": list(VAR), "RandomForest": ["A: class_weight, все данные", "D: undersampling 1:5"]}
pos = np.where(yA1 == 1)[0]; neg = np.where(yA1 == 0)[0]; RES = {}; best_models = {}
for mname, vlist in PLAN.items():
    for v in vlist:
        cw, ratio = VAR[v]; seeds = [0, 1, 2] if ratio else [0]; runs = []
        for sd in seeds:
            ix = np.arange(len(yA1)) if ratio is None else np.r_[pos, np.random.RandomState(sd).choice(neg, min(len(neg), ratio * len(pos)), replace=False)]
            m = make(mname, cw); t = time.time(); m.fit(XA1[ix], yA1[ix]); fit = time.time() - t
            pv = m.predict_proba(XA2)[:, 1]; th = pick_thr(yA2, pv); pt = m.predict_proba(XB)[:, 1]
            r = metr(yB, pt, th); r.update(val_pr_auc=float(average_precision_score(yA2, pv)), fit_sec=fit, train_rows=int(len(ix)), at05=metr(yB, pt, 0.5)); runs.append((r, m, pt))
        keys = ["recall", "fpr", "precision", "f1", "pr_auc", "val_pr_auc", "fit_sec"]
        RES[f"{mname} | {v}"] = dict(model=mname, variant=v, seeds=len(seeds), train_rows=runs[0][0]["train_rows"],
            mean={k: float(np.mean([r[k] for r, _, _ in runs])) for k in keys}, std={k: float(np.std([r[k] for r, _, _ in runs])) for k in keys},
            at05_mean={k: float(np.mean([r["at05"][k] for r, _, _ in runs])) for k in ["recall", "fpr", "precision", "f1"]},
            thr_mean=float(np.mean([r["threshold"] for r, _, _ in runs])), last=dict(tp=runs[-1][0]["tp"], fp=runs[-1][0]["fp"], fn=runs[-1][0]["fn"], tn=runs[-1][0]["tn"]))
        best_models[f"{mname} | {v}"] = (runs[-1][1], runs[-1][0]["threshold"], runs[-1][2])
        print(mname, v, {k: round(x, 3) for k, x in RES[f"{mname} | {v}"]["mean"].items()}, flush=True)
# выбор лучшего варианта HistGB по валидации и сохранение как отдельной версии модели
hk = [k for k in RES if k.startswith("HistGB |") and "undersampling" in k]; bk = max(hk, key=lambda k: RES[k]["mean"]["val_pr_auc"]); RES["best_histgb_undersampling_variant"] = bk
m, th, _ = best_models[bk]; joblib.dump(dict(model=m, threshold=float(th), feats=FEATS, horizon=7, name="HistGB undersampled: " + bk), f"{OUT}/models/final_model_undersampled.joblib")
# график
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for mname, a_ in zip(["LogReg", "HistGB", "RandomForest"], ax):
    ks = [k for k in RES if k.startswith(mname + " |")]; lab = [RES[k]["variant"].split(":")[0] for k in ks]
    x = np.arange(len(ks)); w = .26
    a_.bar(x - w, [RES[k]["mean"]["recall"] for k in ks], w, label="Recall"); a_.bar(x, [RES[k]["mean"]["precision"] for k in ks], w, label="Precision"); a_.bar(x + w, [RES[k]["mean"]["pr_auc"] for k in ks], w, label="PR-AUC")
    a_.set_xticks(x); a_.set_xticklabels(lab); a_.set_ylim(0.6, 1.0); a_.set_title(mname); a_.axhline(.85, ls="--", c="gray", lw=.7)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/docs/figures/09_undersampling.png", dpi=130)
json.dump(RES, open(f"{OUT}/results/undersampling.json", "w"), ensure_ascii=False, indent=1, default=float); print("DONE", flush=True)
