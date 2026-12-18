"""Feature engineering для C-MAPSS: сырые циклы -> признаки offline-хранилища."""
import pandas as pd

OP = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ["unit", "cycle"] + OP + SENSORS
KEY_SENSORS = ["s2", "s4", "s7", "s11", "s12", "s15", "s21"]
FEATURE_COLS = [f"{s}_roll5" for s in KEY_SENSORS] + ["s11_delta", "rul"]
WINDOW = 5
RUL_CAP = 125


def read_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLS)
    return df.dropna(axis=1, how="all")


def compute_features(df, window=WINDOW, with_rul=True, rul_cap=RUL_CAP):
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    out = df[["unit", "cycle"]].copy()
    g = df.groupby("unit")
    for s in KEY_SENSORS:
        out[f"{s}_roll5"] = g[s].transform(lambda x: x.rolling(window, min_periods=1).mean())
    out["s11_delta"] = df["s11"] - g["s11"].transform("first")
    if with_rul:
        out["rul"] = (g["cycle"].transform("max") - df["cycle"]).clip(upper=rul_cap)
    else:
        out["rul"] = None
    return out
