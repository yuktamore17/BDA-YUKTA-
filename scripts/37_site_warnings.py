"""Data for the website's warning simulator: what each risk model catches on the 2020-2024 holdout at every warning level.

Only hours that are not yet above 300 count. Needs the forecasts of 31_holdout.py. Writes docs/data/warn.json.
"""
import importlib.util
import json

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("holdout", "scripts/31_holdout.py")
ho = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ho)
MODELS, LEVELS = ("A", "C", "frozen"), np.arange(2, 91, 2)

quarters, brier = {}, {(m, k): [0.0, 0] for m in MODELS for k in ("own", "weekly")}
for q in ho.QUARTERS:
    d = pd.read_parquet(f"data/holdout_{q}.parquet", columns=["Datetime", "part", "y", "aqi", *MODELS])
    part, t, e = d["part"].to_numpy(), d["Datetime"].to_numpy(), (d["y"].to_numpy(float) > 300).astype(float)
    te = part == "test"
    new = d["aqi"].to_numpy(float)[te] <= 300
    out = {"hours": int(new.sum()), "events": int(e[te][new].sum())}
    for m in MODELS:
        s = d[m].to_numpy(float)
        for k, p in (("own", 1 / (1 + np.exp(-s[te]))), ("weekly", ho.rolling(s, e, t, part, ho.H)[te])):
            b = brier[m, k]
            b[0], b[1] = b[0] + ((p - e[te]) ** 2).sum(), b[1] + te.sum()
            a = p[new][:, None] * 100 > LEVELS
            out[f"{m} {k}"] = [a.sum(0).tolist(), (a & (e[te][new][:, None] > 0)).sum(0).tolist()]          # warnings, correct warnings
    quarters[str(q)] = out
R = pd.read_csv("results/holdout.csv")
R = R[(R.truth == "computed AQI") & (R.limit == 300)].set_index(["model", "map"]).brier
for c, (total, n) in brier.items():
    assert abs(total / n - R[c]) < 1e-6, (c, total / n, R[c])                    # same forecasts as in the paper
json.dump({"levels": LEVELS.tolist(), "brier": {f"{m} {k}": round(v[0] / v[1], 4) for (m, k), v in brier.items()}, "quarters": quarters}, open("docs/data/warn.json", "w"), separators=(",", ":"))
for c in ("A own", "C own", "frozen own", "A weekly", "C weekly", "frozen weekly"):
    w, r = (sum(np.array(x[c][i]) for x in quarters.values()) for i in (0, 1))
    n = sum(x["events"] for x in quarters.values())
    print(c, [(int(LEVELS[i]), round(r[i] / n, 2), round(r[i] / w[i], 2)) for i in (4, 14, 24)])
