import pandas as pd
import pytest

from feature_store.features import RAW_COLS, compute_features, read_raw, FEATURE_COLS


def make_df(n_units=2, n_cycles=8):
    rows = []
    for u in range(1, n_units + 1):
        for c in range(1, n_cycles + 1):
            rows.append([u, c, 0.1, 0.2, 100.0] + [float(c + u + i) for i in range(21)])
    return pd.DataFrame(rows, columns=RAW_COLS)


def test_rolling_mean_first_cycles_use_available_history():
    f = compute_features(make_df())
    u1 = f[f.unit == 1].reset_index(drop=True)
    assert u1.loc[0, "s2_roll5"] == pytest.approx(make_df().query("unit==1").s2.iloc[0])
    assert u1.loc[7, "s2_roll5"] == pytest.approx(make_df().query("unit==1").s2.iloc[3:8].mean())


def test_rul_is_capped_and_zero_at_last_cycle():
    f = compute_features(make_df(n_cycles=200))
    u1 = f[f.unit == 1]
    assert u1.rul.iloc[-1] == 0
    assert u1.rul.max() == 125


def test_delta_is_zero_on_first_cycle():
    f = compute_features(make_df())
    assert (f[f.cycle == 1].s11_delta == 0).all()


def test_no_rul_mode():
    f = compute_features(make_df(), with_rul=False)
    assert f.rul.isna().all()


def test_feature_columns_present():
    f = compute_features(make_df())
    assert set(FEATURE_COLS) <= set(f.columns)
    assert len([c for c in FEATURE_COLS if c.endswith("roll5")]) >= 5


def test_read_raw_parses_whitespace_file(tmp_path):
    line = "1 1 " + " ".join(["0.5"] * 3) + " " + " ".join(["1.0"] * 21) + " \n"
    p = tmp_path / "train_FD001.txt"
    p.write_text(line * 3)
    df = read_raw(p)
    assert list(df.columns) == RAW_COLS and len(df) == 3
