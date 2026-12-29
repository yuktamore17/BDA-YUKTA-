"""Results of the 2025-2026 experiments before and after inputs were cleaned causally.

    python scripts/45_cleaning_effect.py BEFORE        # BEFORE holds results/ and era_recent.parquet of the earlier version
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OLD, NEW = Path(sys.argv[1]), Path("results")
K = ["StationId", "Datetime"]


def value(folder, file, keys, col):
    d = pd.read_csv(folder / file)
    for k, v in keys.items():
        d = d[d[k] == v]
    assert len(d) == 1, (file, keys, len(d))
    return float(d[col].iloc[0])


rows = []
a, b = (pd.read_parquet(p, columns=[*K, "aqi", "y24"]) for p in (OLD / "era_recent.parquet", "data/era_recent.parquet"))
m = a.merge(b, on=K, suffixes=("_old", "_new"))
assert len(m) == len(a)
differ = lambda c: int(((m[f"{c}_old"] - m[f"{c}_new"]).abs().gt(.01) | (m[f"{c}_old"].isna() != m[f"{c}_new"].isna())).sum())
rows += [("Input rows", "count", len(a), len(b)), ("Input AQI values changed", "count", 0, differ("aqi")), ("24 h outcomes changed", "count", 0, differ("y24"))]
HYB, SEV, OLDC = "Current hybrid forecast", "+ weather forecasts", "Risk model 2015-18"
for h in (24, 72):
    tag = "" if h == 24 else " (72 h)"
    for q, kind, file, keys, col in (
            ("July–December 2026: hybrid point forecast", "error", f"recent_point_h{h}.csv", {"model": "Hybrid (full)"}, "MAE"),
            ("July–December 2026: LightGBM with weather", "error", f"recent_point_h{h}.csv", {"model": "+ weather + upwind"}, "MAE"),
            ("July–December 2026: risk model with weather forecasts, own", "score", f"severe_followup_2026_h{h}.csv", {"model": SEV, "map": "own probability"}, "brier"),
            ("July–December 2026: hybrid, weekly map", "score", f"severe_followup_2026_h{h}.csv", {"model": HYB, "map": "rolling map"}, "brier"),
            ("Winter 2025–2026: risk model with weather forecasts, own", "score", f"winter_h{h}.csv", {"limit": 300, "model": SEV, "map": "own probability"}, "brier"),
            ("Winter 2025–2026: hybrid, weekly map", "score", f"winter_h{h}.csv", {"limit": 300, "model": HYB, "map": "rolling map"}, "brier"),
            ("Winter 2025–2026: hybrid, map fixed in autumn", "score", f"winter_h{h}.csv", {"limit": 300, "model": HYB, "map": "fixed map"}, "brier"),
            ("Winter 2025–2026: risk model of 2015–2018, own", "score", f"winter_h{h}.csv", {"limit": 300, "model": OLDC, "map": "own probability"}, "brier")):
        rows.append((q + tag, kind + ("" if h == 24 else " 72"), value(OLD / "results", file, keys, col), value(NEW, file, keys, col)))
R = pd.DataFrame(rows, columns=["quantity", "kind", "before", "after"])
R.to_csv("results/cleaning_before_after.csv", index=False)
print(R.round(4).to_string())
# does any interval against the hybrid change its side of zero?
count = {"comparisons": 0, "changed": [], "scores": 0, "scores within 0.002": 0}
for f, k in (("severe_followup_2026_h24.csv", ["model", "map"]), ("winter_h24.csv", ["limit", "model", "map"]), ("winter_h72.csv", ["limit", "model", "map"]), ("severe_followup_2026_h72.csv", ["model", "map"])):
    x, y = (pd.read_csv(p / f).set_index(k) for p in (OLD / "results", NEW))
    lo, hi = [c for c in x if c.startswith("low")][-1], [c for c in x if c.startswith("high")][-1]
    side = lambda d: np.sign(d[lo]) * (np.sign(d[lo]) == np.sign(d[hi]))
    j = x.index.intersection(y.index)
    move = (y.loc[j, "brier"] - x.loc[j, "brier"]).abs().dropna()
    count["scores"] += len(move)
    count["scores within 0.002"] += int((move < .002).sum())
    ch = [i for i in j if side(x.loc[i]) != side(y.loc[i]) and np.isfinite(x.loc[i, lo])]
    count["comparisons"] += int(sum(np.isfinite(x.loc[i, lo]) and x.loc[i, lo] != x.loc[i, hi] for i in j))
    count["changed"] += [[f, *map(str, i)] for i in ch]
    print(f, "comparisons whose interval changes side:", ch, [(x.loc[i, ["diff", lo, hi]].round(5).tolist(), y.loc[i, ["diff", lo, hi]].round(5).tolist()) for i in ch])
json.dump(count, open("results/cleaning_comparisons.json", "w"), indent=1)
print(count["comparisons"], len(count["changed"]))
