"""Predictive maintenance, NASA C-MAPSS FD001: logistic regression.

target = 1, если до отказа осталось не более HORIZON циклов.
Цикл = один полёт (один снимок в крейсерском режиме), а не сутки:
Saxena et al., PHM'08 (см. docs/SOURCES.md).
"""
import json, glob, os
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

DATA_DIR, OUT_DIR = "data", "out"
HORIZON = 7            # циклов (полётов) до отказа
A1, A2 = 10.0, 13.0    # параметры асимметричной оценки из статьи (формула 9)
CONSEC = 3             # тревога = 3 положительных прогноза подряд

files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
if not files:
    raise SystemExit("В папке data/ нет CSV-файла")
df = pd.read_csv(files[0])
print(f"Датасет: {files[0]}, форма {df.shape}, доля target=1: {df['target'].mean():.4f}")

drop = ["target"] + [c for c in ("unit", "cycle") if c in df.columns]
X = df.drop(columns=drop); y = df["target"]
groups = df["unit"] if "unit" in df.columns else None
if groups is not None:
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
else:
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=y)

# Необязательный undersampling: NEG_RATIO=5 -> оставить 5 отрицательных на 1 положительный (по умолчанию выключен)
NEG_RATIO = int(os.environ.get("NEG_RATIO", "0"))
Xtr, ytr = X.iloc[tr], y.iloc[tr]
if NEG_RATIO > 0:
    rng = np.random.RandomState(0)
    pos_i = np.where(ytr.values == 1)[0]; neg_i = np.where(ytr.values == 0)[0]
    keep = np.r_[pos_i, rng.choice(neg_i, min(len(neg_i), NEG_RATIO * len(pos_i)), replace=False)]
    Xtr, ytr = Xtr.iloc[keep], ytr.iloc[keep]
    print(f"Undersampling 1:{NEG_RATIO}: обучающих строк {len(keep)} из {len(tr)}")
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=None if NEG_RATIO > 0 else "balanced"))
model.fit(Xtr, ytr)
pred = model.predict(X.iloc[te]); yt = y.iloc[te]

cm = confusion_matrix(yt, pred); tn, fp, fn, tp = cm.ravel()
metrics = {
    "horizon_cycles": HORIZON,
    "neg_ratio_undersampling": NEG_RATIO,
    "accuracy": accuracy_score(yt, pred),
    "precision": precision_score(yt, pred, zero_division=0),
    "recall": recall_score(yt, pred),
    "f1": f1_score(yt, pred),
    "false_positive_rate": fp / (fp + tn),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(yt, pred, output_dict=True, zero_division=0),
}

# Оценка по двигателям: асимметричный штраф (Saxena et al., ф. 9)
if groups is not None and "cycle" in df.columns:
    t = df.iloc[te].assign(pred=pred)
    last = df.groupby("unit")["cycle"].max()
    rows = []
    for u, g in t.groupby("unit"):
        g = g.sort_values("cycle"); p = g["pred"].values
        run = np.convolve(p, np.ones(CONSEC), mode="full")[: len(p)]
        idx = np.where(run >= CONSEC)[0]
        rul_alarm = 0 if len(idx) == 0 else int(last[u] - g["cycle"].values[idx[0]])
        d_ = HORIZON - rul_alarm            # d = оценка RUL - истинный RUL
        s = np.exp(-d_ / A1) - 1 if d_ < 0 else np.exp(d_ / A2) - 1
        rows.append((u, rul_alarm, d_, s, len(idx) == 0))
    r = pd.DataFrame(rows, columns=["unit", "rul_at_alarm", "d", "score", "missed"])
    metrics["engine_level"] = {
        "engines_in_test": int(len(r)),
        "missed_engines": int(r["missed"].sum()),
        "early_alarm_engines(d<0)": int((r["d"] < 0).sum()),
        "late_alarm_engines(d>0)": int((r["d"] > 0).sum()),
        "median_rul_at_first_alarm": float(r["rul_at_alarm"].median()),
        "nasa_asymmetric_score_sum": float(r["score"].sum()),
        "nasa_asymmetric_score_mean": float(r["score"].mean()),
    }

for k in ["accuracy", "precision", "recall", "f1", "false_positive_rate"]:
    print(f"{k}: {metrics[k]:.4f}")
print("confusion matrix:\n", cm)
print(classification_report(yt, pred, zero_division=0))
if "engine_level" in metrics:
    print("По двигателям (штраф из статьи, a1=10, a2=13):", json.dumps(metrics["engine_level"], ensure_ascii=False))

os.makedirs(OUT_DIR, exist_ok=True)
joblib.dump(model, os.path.join(OUT_DIR, "model.joblib"))
with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print("Сохранено: out/model.joblib, out/metrics.json")
