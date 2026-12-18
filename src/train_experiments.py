"""Блок 3: baseline, эксперименты, подбор гиперпараметров, финальная модель, гипотезы."""
import pickle, json, time, warnings, joblib, sys, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import *
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
FIG = f"{OUT}/docs/figures"; HORIZON = 7; ASYM1, ASYM2 = 10.0, 13.0
d = pickle.load(open(f"{OUT}/data/processed/features.pkl", "rb")); F, Ft, FEATS, SENS, OPS, rul = d["F"], d["Ft"], d["FEATS"], d["SENS"], d["OPS"], d["rul"]
F["g"] = F.ds * 1000 + F.unit
a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(F, groups=F.g)); A, B = F.iloc[a], F.iloc[b]
a1, a2 = next(GroupShuffleSplit(1, test_size=0.2, random_state=1).split(A, groups=A.g)); A1, A2 = A.iloc[a1], A.iloc[a2]
print("engines train/val/test:", A1.g.nunique(), A2.g.nunique(), B.g.nunique(), flush=True)
RES = dict(split=dict(train_engines=int(A1.g.nunique()), val_engines=int(A2.g.nunique()), test_engines=int(B.g.nunique()),
                     train_rows=len(A1), val_rows=len(A2), test_rows=len(B), pos_test=int(B.target.sum())))

def metr(y, p, th):
    pr = (p >= th).astype(int); tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), precision=tp / max(tp + fp, 1), f1=f1_score(y, pr),
                accuracy=accuracy_score(y, pr), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), threshold=float(th))
def pick_thr(y, p):
    ok = [t for t in np.linspace(0.01, 0.99, 99) if ((p >= t)[y == 1]).mean() >= 0.85]
    return max(ok) if ok else 0.5
XA1, yA1, XA2, yA2, XB, yB = A1[FEATS].values, A1.target.values, A2[FEATS].values, A2.target.values, B[FEATS].values, B.target.values

# 3.1 baseline: логистическая регрессия с параметрами по умолчанию, порог 0.5
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")).fit(XA1, yA1)
pb = base.predict_proba(XB)[:, 1]; RES["baseline"] = metr(yB, pb, 0.5); print("baseline", RES["baseline"], flush=True)
# анализ ошибок baseline
Bb = B.assign(p=pb, pred=(pb >= .5).astype(int))
RES["baseline_errors"] = dict(
    fp_by_ds=Bb[(Bb.pred == 1) & (Bb.target == 0)].groupby("ds").size().to_dict(),
    fn_by_ds=Bb[(Bb.pred == 0) & (Bb.target == 1)].groupby("ds").size().to_dict(),
    fp_rul_le_20=float(((Bb.pred == 1) & (Bb.target == 0) & (Bb.rul <= 20)).sum() / max(((Bb.pred == 1) & (Bb.target == 0)).sum(), 1)),
    fp_rul_le_30=float(((Bb.pred == 1) & (Bb.target == 0) & (Bb.rul <= 30)).sum() / max(((Bb.pred == 1) & (Bb.target == 0)).sum(), 1)))

# 3.2 подбор гиперпараметров (GroupKFold по двигателям, PR-AUC), подвыборка отрицательных для скорости
rs = np.random.RandomState(0); neg = np.where(yA1 == 0)[0]; pos = np.where(yA1 == 1)[0]; ix = np.r_[pos, rs.choice(neg, 30000, replace=False)]
cv = GroupKFold(3); gA1 = A1.g.values
SPACE = {
 "LogReg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced")), {"logisticregression__C": [0.01, 0.1, 1, 10]}, 4),
 "DecisionTree": (DecisionTreeClassifier(class_weight="balanced", random_state=0), {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [5, 20, 50]}, 6),
 "RandomForest": (RandomForestClassifier(n_estimators=100, n_jobs=1, class_weight="balanced_subsample", random_state=0), {"max_depth": [8, 12], "min_samples_leaf": [2, 10]}, 3),
 "HistGB": (HistGradientBoostingClassifier(class_weight="balanced", random_state=0), {"learning_rate": [0.05, 0.1], "max_depth": [3, 5, None], "max_iter": [100, 200]}, 4),
 "MLP": (make_pipeline(StandardScaler(), MLPClassifier(max_iter=150, early_stopping=True, random_state=0)), {"mlpclassifier__hidden_layer_sizes": [(64,), (64, 32)], "mlpclassifier__alpha": [1e-4, 1e-2]}, 3)}
best, tune = {}, {}
for n, (est, grid, it) in SPACE.items():
    t = time.time(); s = RandomizedSearchCV(est, grid, n_iter=it, cv=cv, scoring="average_precision", random_state=0, n_jobs=2).fit(XA1[ix], yA1[ix], groups=gA1[ix])
    best[n] = s.best_estimator_; tune[n] = dict(params={k: str(v) for k, v in s.best_params_.items()}, cv_ap=float(s.best_score_), n_iter=it, sec=round(time.time() - t, 1))
    print(n, tune[n], flush=True)
RES["tuning"] = tune

# финальное обучение на всех строках train, порог на валидации (recall >= 0.85), оценка на тесте
models, P, ev = {}, {}, {}
for n, m in best.items():
    m = clone(m); t = time.time(); m.fit(XA1, yA1); fit_s = time.time() - t
    pv = m.predict_proba(XA2)[:, 1]; th = pick_thr(yA2, pv); pt = m.predict_proba(XB)[:, 1]
    x1 = XB[:1]; lat = []
    for _ in range(100):
        t = time.time(); m.predict_proba(x1); lat.append((time.time() - t) * 1000)
    ev[n] = dict(val_pr_auc=float(average_precision_score(yA2, pv)), fit_sec=round(fit_s, 1), latency_ms_median=float(np.median(lat)),
                 test_at_0_5=metr(yB, pt, 0.5), test_at_thr=metr(yB, pt, th)); models[n] = m; P[n] = pt
    print(n, {k: round(v, 3) for k, v in ev[n]["test_at_thr"].items() if k in ("recall", "fpr", "precision", "pr_auc")}, round(np.median(lat), 2), flush=True)
RES["models"] = ev
bestname = max(ev, key=lambda k: ev[k]["val_pr_auc"]); RES["best_model"] = bestname
print("BEST by validation PR-AUC:", bestname, flush=True)

# глубокая оценка лучшей модели
m = models[bestname]; th = ev[bestname]["test_at_thr"]["threshold"]; pt = P[bestname]
Bd = B.assign(p=pt, pred=(pt >= th).astype(int))
RES["by_dataset"] = {int(k): {kk: float(vv) for kk, vv in dict(recall=recall_score(g.target, g.pred), fpr=((g.pred == 1) & (g.target == 0)).sum() / max((g.target == 0).sum(), 1),
        precision=precision_score(g.target, g.pred, zero_division=0), n_pos=int(g.target.sum())).items()} for k, g in Bd.groupby("ds")}
RES["errors_best"] = dict(fn_rul=Bd[(Bd.pred == 0) & (Bd.target == 1)].rul.value_counts().sort_index().to_dict(),
    fp_share_rul_le_20=float(((Bd.pred == 1) & (Bd.target == 0) & (Bd.rul <= 20)).sum() / max(((Bd.pred == 1) & (Bd.target == 0)).sum(), 1)),
    fp_share_rul_le_30=float(((Bd.pred == 1) & (Bd.target == 0) & (Bd.rul <= 30)).sum() / max(((Bd.pred == 1) & (Bd.target == 0)).sum(), 1)))
# уровень двигателей + асимметричная оценка статьи (a1=10, a2=13), тревога = 3 положительных прогноза подряд
rows = []
for gid, g in Bd.groupby("g"):
    g = g.sort_values("cycle"); p = g.pred.values; run = np.convolve(p, np.ones(3), "full")[:len(p)]; idx = np.where(run >= 3)[0]
    r = 0 if len(idx) == 0 else int(g.rul.values[idx[0]]); dd = HORIZON - r
    rows.append((gid, r, dd, np.exp(-dd / ASYM1) - 1 if dd < 0 else np.exp(dd / ASYM2) - 1, len(idx) == 0))
E = pd.DataFrame(rows, columns=["g", "rul_alarm", "d", "sc", "missed"])
RES["engine_level"] = dict(n=len(E), missed=int(E.missed.sum()), early=int((E.d < 0).sum()), late=int((E.d > 0).sum()), exact=int((E.d == 0).sum()),
    median_rul_at_alarm=float(E.rul_alarm.median()), p10=float(E.rul_alarm.quantile(.1)), p90=float(E.rul_alarm.quantile(.9)),
    score_sum=float(E["sc"].sum()), score_mean=float(E["sc"].mean()))
# официальный тест: последний цикл каждого двигателя, RUL из RUL_FD00X.txt
last = Ft.sort_values(["ds", "unit", "cycle"]).groupby(["ds", "unit"]).tail(1).merge(rul, on=["ds", "unit"], how="left")
RES["official_test"] = dict(n_engines=len(last), n_with_rul=int(last.rul_true.notna().sum()))
last = last.dropna(subset=["rul_true"]); last["y"] = (last.rul_true <= HORIZON).astype(int); pl = m.predict_proba(last[FEATS].values)[:, 1]
RES["official_test"].update(n_pos=int(last.y.sum()), **{k: v for k, v in metr(last.y.values, pl, th).items()})

# гипотезы
def boot(pa, pb_, y, g, n=200):
    ug = np.unique(g); rg = np.random.RandomState(0); idxs = {u: np.where(g == u)[0] for u in ug}; out = []
    for _ in range(n):
        s = np.concatenate([idxs[u] for u in rg.choice(ug, len(ug))]); 
        if y[s].sum() == 0: continue
        out.append(average_precision_score(y[s], pa[s]) - average_precision_score(y[s], pb_[s]))
    return np.percentile(out, [2.5, 50, 97.5]).tolist()
gB = B.g.values; H = {}
H["H1"] = dict(text="Ансамбль/бустинг лучше логистической регрессии по PR-AUC", ci_diff_vs_LR={n: boot(P[n], P["LogReg"], yB, gB) for n in P if n != "LogReg"})
raw_idx = [FEATS.index(c) for c in SENS + OPS]
h2 = HistGradientBoostingClassifier(class_weight="balanced", random_state=0).fit(XA1[:, raw_idx], yA1)
p_raw = h2.predict_proba(XB[:, raw_idx])[:, 1]; p_full = models["HistGB"].predict_proba(XB)[:, 1]
H["H2"] = dict(text="Скользящие признаки (m5/sd5/d5) повышают PR-AUC по сравнению с «сырыми» датчиками (HistGB)", pr_auc_raw=float(average_precision_score(yB, p_raw)),
               pr_auc_full=float(average_precision_score(yB, p_full)), ci_diff=boot(p_full, p_raw, yB, gB))
bt = ev[bestname]["test_at_thr"]
H["H3"] = dict(text="Лучшая модель выполняет бизнес-требования Recall>=0.85 и FPR<0.15 на отложенных двигателях", recall=bt["recall"], fpr=bt["fpr"], ok=bool(bt["recall"] >= .85 and bt["fpr"] < .15))
RES["hypotheses"] = H; print(json.dumps(H, ensure_ascii=False, default=float)[:1500], flush=True)

# графики
plt.rcParams.update({"font.size": 10, "figure.dpi": 130})
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); sh = F.groupby("ds").target.mean() * 100
ax[0].bar(sh.index.astype(str), sh.values, color="#4C78A8"); ax[0].set_title("Доля target=1 по поднаборам, %"); ax[0].set_xlabel("FD00X")
life = F.groupby(["ds", "unit"]).cycle.max(); ax[1].hist(life, bins=30, color="#F58518"); ax[1].set_title("Длина жизни двигателя, циклы"); plt.tight_layout(); plt.savefig(f"{FIG}/01_target_life.png"); plt.close()
f1_ = F[F.ds == 1]; fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for a_, s in zip(ax, ["T30", "Ps30", "phi"]):
    for u in [1, 2, 3, 4]: g = f1_[f1_.unit == u]; a_.plot(-g.rul, g[s], lw=.8)
    a_.set_title(f"{s} (норм.) vs RUL"); a_.set_xlabel("−RUL, циклы")
plt.tight_layout(); plt.savefig(f"{FIG}/02_sensor_trends.png"); plt.close()
c = F[F.ds == 1][SENS].corr(); fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(SENS))); ax.set_xticklabels(SENS, rotation=90, fontsize=7); ax.set_yticks(range(len(SENS))); ax.set_yticklabels(SENS, fontsize=7); plt.colorbar(im); ax.set_title("Корреляции датчиков, FD001"); plt.tight_layout(); plt.savefig(f"{FIG}/03_corr.png"); plt.close()
names = list(ev); fig, ax = plt.subplots(figsize=(7, 3.4)); x = np.arange(len(names)); w = .38
ax.bar(x - w/2, [ev[n]["test_at_thr"]["pr_auc"] for n in names], w, label="PR-AUC", color="#4C78A8"); ax.bar(x + w/2, [ev[n]["test_at_thr"]["precision"] for n in names], w, label="Precision при Recall≥0.85", color="#F58518")
ax.set_xticks(x); ax.set_xticklabels(names); ax.legend(fontsize=8); ax.set_ylim(0, 1.05); ax.set_title("Сравнение моделей на отложенных двигателях"); plt.tight_layout(); plt.savefig(f"{FIG}/04_models.png"); plt.close()
fig, ax = plt.subplots(figsize=(5, 4))
for n in names: pr_, rc_, _ = precision_recall_curve(yB, P[n]); ax.plot(rc_, pr_, label=n)
ax.axvline(.85, ls="--", c="gray", lw=.8); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=8); ax.set_title("Precision–Recall"); plt.tight_layout(); plt.savefig(f"{FIG}/05_pr_curves.png"); plt.close()
fig, ax = plt.subplots(figsize=(3.8, 3.4)); cmx = np.array([[bt["tn"], bt["fp"]], [bt["fn"], bt["tp"]]]); ax.imshow(cmx, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, cmx[i, j], ha="center", va="center", color="black")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["норма", "тревога"]); ax.set_yticklabels(["норма", "отказ ≤7"]); ax.set_title(f"{bestname}, порог {th:.2f}"); plt.tight_layout(); plt.savefig(f"{FIG}/06_confusion.png"); plt.close()
fig, ax = plt.subplots(figsize=(5, 3.2)); ax.hist(E.rul_alarm, bins=range(0, int(E.rul_alarm.max()) + 3), color="#54A24B"); ax.axvline(HORIZON, c="r", ls="--"); ax.set_xlabel("RUL в момент первой тревоги (циклы)"); ax.set_title("Упреждение тревоги по двигателям"); plt.tight_layout(); plt.savefig(f"{FIG}/07_lead.png"); plt.close()
if hasattr(m, "feature_importances_") or hasattr(m, "coef_") or hasattr(m, "named_steps"):
    try:
        from sklearn.inspection import permutation_importance
        sub = np.random.RandomState(0).choice(len(XB), 8000, replace=False)
        pi = permutation_importance(m, XB[sub], yB[sub], scoring="average_precision", n_repeats=2, random_state=0, n_jobs=2)
        top = np.argsort(pi.importances_mean)[::-1][:12]; fig, ax = plt.subplots(figsize=(5.5, 3.6)); ax.barh([FEATS[i] for i in top][::-1], pi.importances_mean[top][::-1], color="#B279A2")
        ax.set_title("Важность признаков (permutation, PR-AUC)"); plt.tight_layout(); plt.savefig(f"{FIG}/08_importance.png"); plt.close(); RES["top_features"] = [FEATS[i] for i in top]
    except Exception as e: print("imp fail", e)
# экспорт
bundle = dict(model=m, threshold=float(th), feats=FEATS, horizon=HORIZON, name=bestname)
joblib.dump(bundle, f"{OUT}/models/final_model.joblib")
import sklearn, numpy, pandas, scipy
open(f"{OUT}/requirements.txt", "w").write(f"python=={sys.version.split()[0]}\nscikit-learn=={sklearn.__version__}\nnumpy=={numpy.__version__}\npandas=={pandas.__version__}\nscipy=={scipy.__version__}\njoblib=={joblib.__version__}\nmatplotlib=={matplotlib.__version__}\n".replace("python==", "# python "))
json.dump(RES, open(f"{OUT}/results/results.json", "w"), ensure_ascii=False, indent=1, default=float); print("ALL DONE", flush=True)
