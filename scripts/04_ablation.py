"""24 h ablations and a GRU sequence baseline. Run with --part ablation or --part gru."""
import argparse
import importlib

import numpy as np
import pandas as pd

from aqi.config import HORIZONS, POLLUTANTS, SEED
from aqi.experts import fit_lgb
from aqi.metrics import scores
from aqi.splits import split_masks

load = importlib.import_module("03_forecast").load


def ablation(h=24):
    meta, X, y, M = load(h)
    now = X["aqi"].to_numpy("float64")
    tr, ga, te = (np.flatnonzero(M[k]) for k in ("train", "gate", "test"))
    hist = [c for c in X if "lag" in c or "_mean" in c or "_std" in c or c.startswith("aqi_trend")]
    nb = [c for c in X if c.startswith("nb_")]
    pol = [c for c in X if c.split("_")[0] in POLLUTANTS]
    cal = [c for c in X if c[-4:] in ("_sin", "_cos")]
    complete = X[POLLUTANTS].notna().all(axis=1).to_numpy()
    cases = {"Full model": ([], True, tr), "No neighbour context": (nb, True, tr),
             "No history (lags, rolling)": (hist, True, tr), "No pollutants (AQI only)": (pol, True, tr),
             "No calendar": (cal, True, tr), "Predict level, not change": ([], False, tr),
             "Train on complete rows only": ([], True, tr[complete[tr]])}
    rows = []
    for name, (drop, resid, i) in cases.items():
        A, b = X.drop(columns=drop), now * resid
        m = fit_lgb(A.iloc[i], y[i] - b[i], A.iloc[ga], y[ga] - b[ga])
        rows.append({"variant": name, "n_train": len(i), **scores(y[te], np.maximum(0, b[te] + m.predict(A.iloc[te])))})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/ablation_h24.csv", index=False)


def gru(steps=24, n_train=300_000):
    """One GRU over the last 24 h of the 13 raw series, predicting all horizons."""
    import keras
    from keras import layers as L
    keras.utils.set_random_seed(SEED)
    f = pd.read_parquet("data/features.parquet", columns=["StationId", "Datetime", *POLLUTANTS, "aqi", *[f"y{h}" for h in HORIZONS]])
    V, start, off = [], [], 0
    for _, g in f.groupby("StationId", sort=False):          # back to a gap-free hourly grid
        i = ((g.Datetime - g.Datetime.iloc[0]) // pd.Timedelta(hours=1)).to_numpy()
        a = np.full((i[-1] + steps, 13), np.nan, "float32")
        a[i + steps - 1] = g[[*POLLUTANTS, "aqi"]]
        V.append(a)
        start.append(off + i)
        off += len(a)
    V, start = np.concatenate(V), np.concatenate(start)
    masks = {h: split_masks(f["Datetime"], h) for h in HORIZONS}
    now = f["aqi"].to_numpy("float64")
    Y = f[[f"y{h}" for h in HORIZONS]].to_numpy("float64")
    ok = np.isfinite(Y).all(1)
    tr = np.flatnonzero(masks[72]["train"] & ok)
    tr = np.sort(np.random.default_rng(SEED).choice(tr, n_train, replace=False))
    ga = np.flatnonzero(masks[72]["gate"] & ok)
    q1, med, q3 = np.nanpercentile(V[start[tr]], [25, 50, 75], axis=0)
    Z = np.clip((V - med) / np.maximum(q3 - q1, 1e-6), -8, 8)
    Z = np.concatenate([np.nan_to_num(Z), np.isnan(V)], 1).astype("float32")
    seq = lambda i: Z[start[i][:, None] + np.arange(steps)]
    inp = L.Input((steps, 26))
    z = L.Dense(64, activation="relu")(L.GRU(64)(inp))
    net = keras.Model(inp, L.Dense(4)(z))
    net.compile(keras.optimizers.Adam(1e-3), "mae")
    net.fit(seq(tr), (Y[tr] - now[tr, None]) / 50, validation_data=(seq(ga), (Y[ga] - now[ga, None]) / 50),
            batch_size=512, epochs=12, verbose=2,
            callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    rows = []
    for j, h in enumerate(HORIZONS):
        te = np.flatnonzero(masks[h]["test"] & np.isfinite(Y[:, j]))
        d = np.concatenate([net.predict(seq(c), batch_size=8192, verbose=0)[:, j] for c in np.array_split(te, 10)])
        rows.append({"model": "GRU (24 h window)", "seed": 0, **scores(Y[te, j], np.maximum(0, now[te] + d * 50)), "horizon": h})
    pd.DataFrame(rows).to_csv("results/gru.csv", index=False)
    print(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["ablation", "gru"], required=True)
    {"ablation": ablation, "gru": gru}[ap.parse_args().part]()
