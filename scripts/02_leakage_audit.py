"""Rebuild the original experiment, then remove its shortcuts one at a time."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from aqi.config import POLLUTANTS, SEED
from aqi.features import bucketize
from aqi.metrics import scores

SPLITS = ("random", "chronological", "station")


def original_net(n):
    """The published architecture (16-12 units, BN, dropout 0.3, L2)."""
    import keras
    from keras import layers as L, regularizers as R
    keras.utils.set_random_seed(SEED)
    wide, deep = L.Input((1,)), L.Input((n,))
    x = L.BatchNormalization()(deep)
    for u in (16, 12):
        x = L.Dropout(0.3)(L.Dense(u, activation="relu", kernel_regularizer=R.l2(0.01))(x))
        if u == 16:
            x = L.BatchNormalization()(x)
    m = keras.Model([wide, deep], L.Dense(1, kernel_regularizer=R.l2(0.01))(L.Concatenate()([wide, x])))
    m.compile(keras.optimizers.Adam(5e-4), "mse")
    return m


def run(d, bucket, split):
    if split == "random":
        tr, rest = train_test_split(np.arange(len(d)), test_size=0.15, random_state=SEED)
        va, te = train_test_split(rest, test_size=0.33, random_state=SEED)
    elif split == "chronological":
        o = np.argsort(d["Datetime"].to_numpy(), kind="stable")
        tr, va, te = np.split(o, [int(.85 * len(d)), int(.95 * len(d))])
    else:                                                    # unseen stations
        ids = np.random.default_rng(SEED).permutation(sorted(d.StationId.unique()))
        te, va = (np.flatnonzero(d.StationId.isin(s)) for s in (ids[:4], ids[4:6]))
        tr = np.flatnonzero(~d.StationId.isin(ids[:6]))
    y = d["AQI"].to_numpy()
    wide = bucketize(y)[:, None].astype("float32") * bucket  # zeros when removed
    deep = d[POLLUTANTS].to_numpy()
    deep = RobustScaler().fit(deep[tr]).transform(deep).astype("float32")
    X = np.hstack([wide, deep])
    g = LGBMRegressor(n_estimators=200, learning_rate=.05, max_depth=5, min_child_samples=20,
                      subsample=.8, colsample_bytree=.8, reg_alpha=.1, reg_lambda=1.,
                      verbosity=-1, random_state=SEED).fit(X[tr], y[tr])
    net = original_net(deep.shape[1])
    import keras
    net.fit([wide[tr], deep[tr]], y[tr], validation_data=([wide[va], deep[va]], y[va]),
            batch_size=128, epochs=60, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                       keras.callbacks.ReduceLROnPlateau(patience=3, factor=.5)])
    N = lambda i: net.predict([wide[i], deep[i]], batch_size=8192, verbose=0).ravel()
    nv, nt, gv, gt = N(va), N(te), g.predict(X[va]), g.predict(X[te])
    w = min(np.linspace(0, 1, 21), key=lambda w: np.abs(w * nv + (1 - w) * gv - y[va]).mean())
    out = []
    for name, p in (("Wide & Deep", nt), ("LightGBM", gt), ("Hybrid", w * nt + (1 - w) * gt)):
        out.append({"model": name, "bucket_input": bool(bucket), "split": split, **scores(y[te], p),
                    "AUC_gt200": roc_auc_score(y[te] > 200, p), "n_test": len(te)})
    if bucket and split == "random":                         # no pollutants at all
        med = pd.Series(y[tr]).groupby(wide[tr, 0]).median()
        p = med.loc[wide[te, 0]].to_numpy()
        out.append({"model": "Bucket lookup table (no sensors)", "bucket_input": True, "split": split,
                    **scores(y[te], p), "AUC_gt200": roc_auc_score(y[te] > 200, p), "n_test": len(te)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/station_hour.csv")
    ap.add_argument("--split", choices=SPLITS, help="run one split only (they can run in parallel)")
    a = ap.parse_args()
    if a.split:
        d = pd.read_csv(a.csv, parse_dates=["Datetime"], dtype={"AQI_Bucket": "string"}).dropna().reset_index(drop=True)
        print(f"dropna() keeps {len(d):,} rows from {d.StationId.nunique()} stations")
        rows = run(d, 1, a.split) + run(d, 0, a.split)
        pd.DataFrame(rows).to_csv(f"results/leakage_{a.split}.csv", index=False)
    else:
        for s in SPLITS:
            subprocess.run([sys.executable, __file__, "--csv", a.csv, "--split", s], check=True)
    parts = [Path(f"results/leakage_{s}.csv") for s in SPLITS]
    if all(p.exists() for p in parts):
        t = pd.concat(map(pd.read_csv, parts))
        t.to_csv("results/leakage_audit.csv", index=False)
        print(t.round(3).to_string())
