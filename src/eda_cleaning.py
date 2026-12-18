"""EDA и проверка очистки данных

Запуск из корня проекта:
    python src/eda_cleaning.py --sqlite pm.db            # из SQLite
    python src/eda_cleaning.py --pg                      # из PostgreSQL (PG_* из окружения)
Результат: docs/eda/eda_report.md и графики docs/eda/*.png
"""
import argparse, os, re, sqlite3
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--sqlite", default="pm.db")
ap.add_argument("--pg", action="store_true")
ap.add_argument("--out", default="docs/eda")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

if a.pg:
    import psycopg2
    con = psycopg2.connect(host=os.getenv("PG_HOST", "127.0.0.1"), port=os.getenv("PG_PORT", "5432"),
                           dbname=os.getenv("PG_DB", "rul"), user=os.getenv("PG_USER", "postgres"),
                           password=os.getenv("PG_PASSWORD", ""))
    pref = "layers."
else:
    con = sqlite3.connect(a.sqlite)
    pref = ""

def load(t):
    return pd.read_sql(f"SELECT * FROM {pref}{t}", con)

raw, cl = load("raw_train"), load("cleaned_train")
enr = load("enriched_train")
try:
    feat = load("features_train")
except Exception:
    feat = None

L = []
def h(t): L.append(f"\n## {t}\n")
def p(x): L.append(str(x))
def code(df): L.append("```\n" + df.to_string() + "\n```")

def find(df, pattern):
    for c in df.columns:
        if re.search(pattern, str(c), re.I):
            return c
    return None

uid = find(cl, r"^(unit|engine)")
cyc = find(cl, r"cycle|time")
ds = "ds" if "ds" in cl.columns else None
key = [c for c in (ds, uid) if c]
tgt = find(enr, r"^target$|label|fail")
rul = find(enr, r"^rul$")
service = {c for c in (ds, uid, cyc, tgt, rul) if c}
num = [c for c in cl.select_dtypes(include=[np.number]).columns if c not in service]
cat = [c for c in cl.columns if c not in num and c not in service]
# дискретные числовые (режим работы, номер набора) считаем категориальными
const = [c for c in num if cl[c].nunique() <= 1]
cat += [c for c in num if 1 < cl[c].nunique() <= 10]
num = [c for c in num if c not in cat and c not in const]
num_all = num + const

# 1. Структура
h("1. Структура датасета")
for name, df in [("raw_train", raw), ("cleaned_train", cl), ("enriched_train", enr)] + ([("features_train", feat)] if feat is not None else []):
    p(f"- {name}: {df.shape[0]} строк, {df.shape[1]} столбцов")
p(f"\nИдентификатор двигателя: {uid}; цикл: {cyc}; числовых признаков: {len(num)}; категориальных/дискретных: {len(cat)}")
if uid:
    g = cl.groupby(key).size()
    p(f"Двигателей: {len(g)}; циклов на двигатель: от {g.min()} до {g.max()} (среднее {g.mean():.1f})")
    if ds:
        p("\nПо поднаборам (ds):")
        code(pd.DataFrame({"строк": cl.groupby(ds).size(), "двигателей": cl.groupby(ds)[uid].nunique()}))
p("\nТипы столбцов (cleaned_train):")
code(cl.dtypes.astype(str).to_frame("dtype").T)
p("\nПервые строки:")
code(cl.head())

# 2. Статистика
h("2. Статистический анализ признаков")
p("Числовые признаки:")
d = cl[num].describe().T
d["skew"] = cl[num].skew()
code(d.round(3))
p(f"\nКонстантные признаки во всём датасете: {const if const else 'нет'}")
if ds:
    cb = {int(k): [c for c in num if g_[c].nunique() <= 1] for k, g_ in cl.groupby(ds)}
    p("Константные признаки внутри каждого поднабора (ds): " + "; ".join(f"{k}: {v if v else 'нет'}" for k, v in cb.items()))
p("\nКатегориальные / дискретные признаки:")
for c in cat:
    vc = cl[c].value_counts()
    p(f"\n{c}: {cl[c].nunique()} значений")
    code(pd.DataFrame({"count": vc, "share_%": (vc / len(cl) * 100).round(2)}))

# 3. Корреляции
h("3. Корреляции")
use = [c for c in num if c not in const]
corr = cl[use].corr()
plt.figure(figsize=(11, 9))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(); plt.xticks(range(len(use)), use, rotation=90, fontsize=7); plt.yticks(range(len(use)), use, fontsize=7)
plt.title("Корреляции признаков (cleaned_train)"); plt.tight_layout()
plt.savefig(f"{a.out}/corr_heatmap.png", dpi=120); plt.close()
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
strong = pairs[pairs.abs() > 0.9].sort_values(key=abs, ascending=False)
p(f"Пар признаков с |r| > 0.9: {len(strong)} (мультиколлинеарность)")
code(strong.head(10).round(3).to_frame("r"))
y = rul or tgt
if y:
    e = enr[use + [y]] if all(c in enr.columns for c in use) else enr.select_dtypes(include=[np.number])
    cy = e.corr()[y].drop(y).dropna().sort_values(key=abs, ascending=False)
    p(f"\nТоп-10 корреляций признаков с {y}:")
    code(cy.head(10).round(3).to_frame("r"))

# 4. Выбросы
h("4. Выбросы (правило 1.5·IQR)")
rows = []
for c in use:
    q1, q3 = cl[c].quantile([.25, .75]); i = q3 - q1
    n = int(((cl[c] < q1 - 1.5 * i) | (cl[c] > q3 + 1.5 * i)).sum())
    rows.append((c, n, round(n / len(cl) * 100, 2)))
out = pd.DataFrame(rows, columns=["feature", "outliers", "share_%"]).set_index("feature").sort_values("outliers", ascending=False)
code(out.head(15))
top = out.head(8).index.tolist()
if top:
    plt.figure(figsize=(12, 4))
    plt.boxplot([cl[c].dropna() for c in top]); plt.xticks(range(1, len(top) + 1), top); plt.xticks(rotation=45)
    plt.title("Боксплоты признаков с наибольшим числом выбросов"); plt.tight_layout()
    plt.savefig(f"{a.out}/outliers_box.png", dpi=120); plt.close()

# 5. Целевая переменная
h("5. Сбалансированность целевой переменной")
if tgt:
    if ds and ds in enr.columns:
        p("Доля target=1 по поднаборам:")
        code(enr.groupby(ds)[tgt].agg(["mean", "sum", "count"]).round(4))
    vc = enr[tgt].value_counts().sort_index()
    sh = (vc / vc.sum() * 100).round(2)
    code(pd.DataFrame({"count": vc, "share_%": sh}))
    ratio = vc.max() / max(vc.min(), 1)
    p(f"\nСоотношение классов {ratio:.1f}:1. " + ("Классы несбалансированы: нужны метрики Recall/PR-AUC, взвешивание классов или undersampling." if ratio > 3 else "Классы близки к сбалансированным."))
    plt.figure(figsize=(4, 3.5)); vc.plot.bar(); plt.title(f"Баланс {tgt}"); plt.tight_layout()
    plt.savefig(f"{a.out}/target_balance.png", dpi=120); plt.close()
else:
    p("Столбец target не найден в enriched_train.")

# 6. Очистка
h("6. Очистка данных: проверка результата")
def miss(df): return int(df.isna().sum().sum())
def dups(df): return int(df.duplicated().sum())
code(pd.DataFrame({"raw_train": [len(raw), miss(raw), dups(raw)], "cleaned_train": [len(cl), miss(cl), dups(cl)]},
                  index=["строк", "пропусков", "дубликатов"]))
if uid and cyc:
    key_s = ", ".join(key + [cyc])
    n_dup = int(cl.duplicated(key + [cyc]).sum())
    p(f"\nДубликатов по ключу ({key_s}) в cleaned_train: {n_dup}")
ren = [(r, c) for r, c in zip(raw.columns, cl.columns) if r != c] if len(raw.columns) == len(cl.columns) else []
if ren:
    p("\nПереименование столбцов raw -> cleaned (первые 10):")
    code(pd.DataFrame(ren[:10], columns=["raw", "cleaned"]))
p("\nВычисляемые столбцы:")
new_enr = [c for c in enr.columns if c not in cl.columns]
p(f"- enriched_train добавляет: {new_enr}")
if feat is not None:
    new_f = [c for c in feat.columns if c not in enr.columns]
    p(f"- features_train добавляет {len(new_f)} столбцов, например: {new_f[:8]}")
p("\nКатегориальные значения: " + (", ".join(f"{c} ({cl[c].nunique()} знач.)" for c in cat) if cat else "нет"))

open(f"{a.out}/eda_report.md", "w", encoding="utf-8").write("# EDA и очистка данных\n" + "\n".join(L))
print("Готово:", f"{a.out}/eda_report.md")
