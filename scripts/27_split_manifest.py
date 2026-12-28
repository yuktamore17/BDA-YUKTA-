"""Write the exact split boundaries and row counts used for every period and horizon."""
import json

import pandas as pd

from aqi.recent import recent_masks
from aqi.splits import split_masks

WINTER = dict(train_end=pd.Timestamp("2025-08-01"), test_start=pd.Timestamp("2025-10-01"), test_end=pd.Timestamp("2026-04-01"))
out = {}
for name, path, fn in (("2019-2020", "data/features.parquet", split_masks), ("2026", "data/era_recent.parquet", recent_masks), ("winter 2025-26", "data/era_recent.parquet", lambda t, h: recent_masks(t, h, **WINTER))):
    d = pd.read_parquet(path, columns=["Datetime", "y24", "y72"])
    for h in (24, 72):
        for part, m in fn(d["Datetime"], h).items():
            t = d["Datetime"][m & d[f"y{h}"].notna()]
            day = pd.Series(t.dt.normalize().unique()).sort_values()
            cut = day.diff() > pd.Timedelta(days=4)
            blocks = [[str(g.min().date()), str(g.max().date())] for _, g in day.groupby(cut.cumsum())]
            out[f"{name} | {h} h | {part}"] = {"rows": len(t), "first origin": str(t.min()), "last origin": str(t.max()), "last outcome": str(t.max() + pd.Timedelta(hours=h)), "blocks of origins": blocks}
json.dump(out, open("results/split_manifest.json", "w"), indent=1)
for k, v in out.items():
    print(k, v["rows"], v["first origin"], v["last outcome"], len(v["blocks of origins"]))
