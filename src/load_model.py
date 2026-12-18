"""Загрузка финальной модели с проверкой (sanity check)."""
import sys, joblib, numpy as np
path = sys.argv[1] if len(sys.argv) > 1 else "models/final_model.joblib"
b = joblib.load(path)
m, feats, th = b["model"], b["feats"], b["threshold"]
x = np.zeros((2, len(feats)))
p = m.predict_proba(x)[:, 1]
assert p.shape == (2,) and np.all((0 <= p) & (p <= 1)), "модель вернула некорректные вероятности"
print(f"OK: {b['name']}, признаков {len(feats)}, порог {th:.2f}, горизонт {b['horizon']} циклов, p(нулевой вектор)={p[0]:.3f}")
