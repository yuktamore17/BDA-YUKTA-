"""Write the small JSON files the website reads (docs/data)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from aqi.config import HORIZONS, TEST_END, TEST_START

OUT = Path("docs/data")
STATES = dict(AP="Andhra Pradesh", AS="Assam", BR="Bihar", CH="Chandigarh", DL="Delhi", GJ="Gujarat", HR="Haryana",
              JH="Jharkhand", KA="Karnataka", KL="Kerala", MH="Maharashtra", ML="Meghalaya", MP="Madhya Pradesh",
              MZ="Mizoram", OD="Odisha", PB="Punjab", RJ="Rajasthan", TG="Telangana", TN="Tamil Nadu",
              UP="Uttar Pradesh", WB="West Bengal")
GRID = pd.date_range(TEST_START, TEST_END, freq="6h", inclusive="left")


def ints(s):
    return [None if pd.isna(v) else int(round(v)) for v in s]


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":")))


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    seen = pd.read_parquet("data/features.parquet", columns=["StationId", "Datetime"])
    seen = set(seen[seen.Datetime < "2019-01-01"].StationId)
    st, curves = {}, []
    for h in HORIZONS:
        p = pd.read_parquet(f"data/pred_h{h}.parquet")
        q = pd.read_parquet(f"data/interval_h{h}.parquet")
        assert (p.StationId.to_numpy() == q.StationId.to_numpy()).all() and (p.Datetime.to_numpy() == q.Datetime.to_numpy()).all()
        p["lo"], p["hi"] = q["lo|Adaptive, regime"].to_numpy(), q["hi|Adaptive, regime"].to_numpy()
        p["t"] = p.Datetime + pd.Timedelta(hours=h)
        w = p[p.aqi <= 300]
        e = (w.y > 300).to_numpy()
        for thr in range(100, 351, 5):
            a = (w["Equal average"] > thr).to_numpy()
            curves.append([h, thr, round(float((a & e).sum() / e.sum()), 4),
                           round(float((a & e).sum() / max(1, a.sum())), 4), round(float(a.mean()), 4)])
        for s, g in p.groupby("StationId"):
            g = g.set_index("t").reindex(GRID)
            o = st.setdefault(s, {"y": pd.Series(np.nan, GRID), "f": {}})
            o["y"] = o["y"].fillna(g.y)
            o["f"][h] = {"p": ints(g["Equal average"]), "lo": ints(g.lo), "hi": ints(g.hi)}
    index = []
    for s, o in sorted(st.items()):
        dump(f"{s}.json", {"y": ints(o["y"]), "f": o["f"]})
        index.append({"id": s, "state": STATES[s[:2]], "seen": s in seen, "mean": int(round(o["y"].mean())),
                      "n": int(o["y"].notna().sum())})
    pt = pd.read_csv("results/summary_point.csv")
    lk = pd.read_csv("results/leakage_audit.csv")
    dump("index.json", {
        "start": str(TEST_START.date()), "stepHours": 6, "stations": index, "alertCurve": curves,
        "leakage": lk[lk.model.isin(["Hybrid"]) | lk.model.str.startswith("Bucket")][["model", "bucket_input", "split", "R2", "MAE"]].round(3).to_dict("records"),
        "models": pt[["horizon", "model", "MAE", "R2"]].round(3).to_dict("records")})
    size = sum(f.stat().st_size for f in OUT.iterdir())
    print(len(index), "stations,", round(size / 1e6, 1), "MB")
