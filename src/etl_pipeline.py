"""ETL: файлы C-MAPSS -> raw -> cleaned -> enriched -> features (SQLite вместо PostgreSQL)."""
import sqlite3, pickle, numpy as np, pandas as pd, joblib, os, sys
from sklearn.cluster import KMeans
SRC = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
HORIZON = 7
RAWC = ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [f"s{i}" for i in range(1, 22)]
NAMES = ["T2","T24","T30","T50","P2","P15","P30","Nf","Nc","epr","Ps30","phi","NRf","NRc","BPR","farB","htBleed","Nf_dmd","PCNfR_dmd","W31","W32"]
CONST = ["T2", "P2", "farB", "Nf_dmd", "PCNfR_dmd"]   # постоянны в FD001/FD003
SENS = [n for n in NAMES if n not in CONST]
OPS = ["op_setting_1", "op_setting_2", "op_setting_3"]

def load(k, kind):
    d = pd.read_csv(f"{SRC}/{kind}_FD00{k}.txt", sep=r"\s+", header=None).iloc[:, :26]; d.columns = RAWC
    d.insert(0, "ds", k); return d

def main():
    con = sqlite3.connect(f"{OUT}/pm.db")
    tr = pd.concat([load(k, "train") for k in range(1, 5)]); te = pd.concat([load(k, "test") for k in range(1, 5)])
    rul = pd.concat([pd.DataFrame({"ds": k, "unit": range(1, len(r) + 1), "rul_true": r})
                     for k in range(1, 5) for r in [np.loadtxt(f"{SRC}/RUL_FD00{k}.txt")]])
    tr.to_sql("raw_train", con, if_exists="replace", index=False); te.to_sql("raw_test", con, if_exists="replace", index=False)
    rul.to_sql("raw_rul", con, if_exists="replace", index=False)
    con.executescript(open(f"{OUT}/sql/layers.sql", encoding="utf-8").read())
    tr = pd.read_sql("SELECT * FROM enriched_train ORDER BY ds, unit, cycle", con)
    te = pd.read_sql("SELECT * FROM cleaned_test ORDER BY ds, unit, cycle", con)
    # KMeans по режимам работы (FD002/FD004: 6 режимов)
    km = {}
    for df in (tr, te): df["cond"] = 0
    for k in (2, 4):
        km[k] = KMeans(6, n_init=5, random_state=0).fit(tr.loc[tr.ds == k, OPS])
        for df in (tr, te): df.loc[df.ds == k, "cond"] = km[k].predict(df.loc[df.ds == k, OPS])
    for df in (tr, te): df[SENS] = df[SENS].astype(float)
    stats = {key: (g[SENS].mean(), g[SENS].std().replace(0, 1)) for key, g in tr.groupby(["ds", "cond"])}
    def feats(df, norm=True, roll=True):
        df = df.copy()
        if norm:
            for key, idx in df.groupby(["ds", "cond"]).groups.items():
                mu, sd = stats[key]; df.loc[idx, SENS] = (df.loc[idx, SENS] - mu) / sd
        if not roll: return df
        g = df.groupby(["ds", "unit"])[SENS]
        m5 = g.rolling(5, min_periods=1).mean().reset_index(level=[0, 1], drop=True).add_suffix("_m5")
        s5 = g.rolling(5, min_periods=1).std().reset_index(level=[0, 1], drop=True).fillna(0).add_suffix("_sd5")
        d5 = (df[SENS] - g.shift(5)).fillna(0).add_suffix("_d5")
        return pd.concat([df, m5, s5, d5], axis=1)
    F = feats(tr); Ft = feats(te)
    FEATS = SENS + [s + x for s in SENS for x in ("_m5", "_sd5", "_d5")] + OPS
    F.to_sql("features_train", con, if_exists="replace", index=False)
    pickle.dump(dict(F=F, Ft=Ft, FEATS=FEATS, SENS=SENS, OPS=OPS, rul=rul, raw_tr=tr, raw_te=te), open(f"{OUT}/data/processed/features.pkl", "wb"))
    joblib.dump(dict(km=km, stats=stats, SENS=SENS, OPS=OPS, FEATS=FEATS), f"{OUT}/models/preproc.joblib")
    # EDA-статистика
    eda = dict(
        shapes=dict(raw_train=len(tr), raw_test=len(te), engines_train=int(tr.groupby(["ds"]).unit.nunique().sum())),
        dups_raw=int(pd.read_sql("SELECT COUNT(*)-COUNT(DISTINCT ds||'-'||unit||'-'||cycle) AS d FROM raw_train", con).d[0]),
        nulls=int(tr.isna().sum().sum()),
        target_share=tr.groupby("ds").target.mean().round(4).to_dict(),
        life=tr.groupby(["ds", "unit"]).cycle.max().groupby("ds").agg(["min", "mean", "max"]).round(1).to_dict("index"),
        const_by_ds={int(k): [c for c in OPS + NAMES if g[c].nunique() <= 1] for k, g in tr.groupby("ds")})
    pickle.dump(eda, open(f"{OUT}/results/eda.pkl", "wb")); print("ETL done", eda["shapes"], eda["target_share"], flush=True)
main()
