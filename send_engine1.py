import requests, pandas as pd

URL = "http://localhost:8000"
NAMES = ["T2","T24","T30","T50","P2","P15","P30","Nf","Nc","epr","Ps30","phi",
         "NRf","NRc","BPR","farB","htBleed","Nf_dmd","PCNfR_dmd","W31","W32"]
SENS = ["T24","T30","T50","P15","P30","Nf","Nc","epr","Ps30","phi","NRf","NRc",
        "BPR","htBleed","W31","W32"]

d = pd.read_csv("data/raw/train_FD001.txt", sep=r"\s+", header=None).iloc[:, :26]
e = d[d[0] == 1].values

requests.post(f"{URL}/reset/1/1")
res = []
for v in e:
    s = dict(zip(NAMES, v[5:]))
    body = dict(ds=1, unit=1, cycle=int(v[1]),
                op_settings=[float(x) for x in v[2:5]],
                sensors={k: float(s[k]) for k in SENS})
    r = requests.post(f"{URL}/predict_raw", json=body)
    r.raise_for_status()
    res.append((int(v[1]), r.json()["probability"], r.json()["alert"]))

for c, p, a in res:
    if c <= 3 or c % 20 == 0 or c >= len(res) - 12:
        print(c, round(p, 4), a)