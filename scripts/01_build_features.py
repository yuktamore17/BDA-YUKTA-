"""Raw CSV -> leak-free feature table, plus a small Dask scaling benchmark."""
import argparse
import json
import time
from pathlib import Path

from aqi.features import build_features, load_raw

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/station_hour.csv")
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    df = load_raw(a.csv)
    if a.benchmark:
        t = {}
        for w in (1, 2, 4):
            runs = []
            for _ in range(3):
                s = time.perf_counter()
                build_features(df, workers=w)
                runs.append(time.perf_counter() - s)
            t[w] = sorted(runs)[1]
        Path("results/dask_scaling.json").write_text(json.dumps(t, indent=1))
        print("median seconds by workers", t)
    f = build_features(df)
    f.to_parquet("data/features.parquet")
    print(f"{len(df):,} raw rows -> {len(f):,} rows, {f.StationId.nunique()} stations, {f.shape[1]} columns")
