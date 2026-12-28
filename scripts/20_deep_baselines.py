"""Neural baselines: patch transformer, the same with attention between nearby stations, DLinear and a TCN.

One sample is one forecast hour with every station: 168 h of history per station, cut into 24 h patches.
All networks predict the change from the current AQI (absolute error) and P(AQI > 300) for 24 and 72 h.

    python scripts/20_deep_baselines.py --period 2026 --net graph --seed 0
"""
import argparse
import json
import time

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers as L
from keras import ops as K

from aqi.config import SEED
from aqi.recent import geometry, recent_masks
from aqi.severe import LIMIT
from aqi.splits import split_masks

HIST, PATCH, D, H = 168, 24, 64, (24, 72)
RADIUS_KM = 300
VARS = {2019: ["aqi", "PM2.5", "PM10", "NO2", "O3", "CO"],
        2026: ["aqi", "PM2.5", "PM10", "NO2", "O3", "CO", "wind_from_e", "wind_from_n", "temp", "rh"]}


def cube(period):
    """Hourly (time, station, variable) array, targets, and (N, N) link matrix."""
    if period == 2019:
        f = pd.read_parquet("data/features.parquet", columns=["StationId", "State", "Datetime", *VARS[period], *[f"y{h}" for h in H]])
        s = f.drop_duplicates("StationId").sort_values("StationId")["State"].to_numpy()
        near = s[:, None] == s[None]
    else:
        f = pd.read_parquet("data/era_recent.parquet", columns=["StationId", "Datetime", *VARS[period], *[f"y{h}" for h in H]])
        st = json.load(open("data/recent_stations.json"))
        ids = np.sort(f["StationId"].unique())
        near = geometry(*(np.array([st[str(i)][k] for i in ids]) for k in ("lat", "lon")))[0] < RADIUS_KM
    times = pd.date_range(f["Datetime"].min(), f["Datetime"].max(), freq="h")
    ids = np.sort(f["StationId"].unique())
    i, j = times.get_indexer(f["Datetime"]), np.searchsorted(ids, f["StationId"])
    X = np.full((len(times), len(ids), len(VARS[period])), np.nan, "float32")
    X[i, j] = f[VARS[period]]
    Y = np.full((len(times), len(ids), len(H)), np.nan, "float32")
    Y[i, j] = f[[f"y{h}" for h in H]]
    return times, ids, X, Y, near


class Block(L.Layer):
    """Pre-norm self-attention over the second-to-last axis, with an optional mask."""

    def __init__(self, heads=4, drop=.1, **kw):
        super().__init__(**kw)
        self.n1, self.n2 = L.LayerNormalization(), L.LayerNormalization()
        self.att = L.MultiHeadAttention(heads, D // heads, dropout=drop)
        self.ff = keras.Sequential([L.Dense(2 * D, activation="gelu"), L.Dropout(drop), L.Dense(D)])

    def call(self, x, link=None, training=False):
        z = self.n1(x)
        x = x + self.att(z, z, attention_mask=link, training=training)
        return x + self.ff(self.n2(x), training=training)


class Net(keras.Model):
    def __init__(self, n_vars, graph):
        super().__init__()
        self.emb, self.pos = L.Dense(D), L.Embedding(HIST // PATCH, D)
        self.time = [Block() for _ in range(2)]
        self.space = [Block() for _ in range(2)] if graph else []
        self.cal, self.norm = L.Dense(D, activation="gelu"), L.LayerNormalization()
        self.mix = L.Dense(D, activation="gelu")
        self.delta, self.logit = L.Dense(len(H), kernel_initializer="zeros"), L.Dense(len(H))
        self.nv = n_vars

    def call(self, inp, training=False):
        x, c, link = inp                                            # (B, N, HIST, 2V), (B, C), (B, N, N)
        B, N = K.shape(x)[0], K.shape(x)[1]
        P = HIST // PATCH
        z = self.emb(K.reshape(x, (B * N, P, PATCH * 2 * self.nv))) + self.pos(K.arange(P))
        for b in self.time:
            z = b(z, training=training)
        z = self.mix(K.concatenate([z[:, -1], K.mean(z, 1)], -1))
        z = K.reshape(z, (B, N, D)) + self.cal(c)[:, None]
        for b in self.space:
            z = b(z, link=link, training=training)
        z = self.norm(z)
        return self.delta(z), self.logit(z)


class Linear(keras.Model):
    """DLinear: separate linear maps for the moving average of the AQI history and for the rest.

    As published, a series is forecast from its own history. With all variables as inputs the gate loss was far higher."""

    def __init__(self):
        super().__init__()
        self.smooth = L.AveragePooling1D(25, 1, "same")
        self.trend, self.rest = (L.Dense(2 * len(H), kernel_initializer="zeros") for _ in range(2))

    def call(self, inp, training=False):
        x = inp[0][..., :1]
        B, N = K.shape(x)[0], K.shape(x)[1]
        x = K.reshape(x, (B * N, HIST, 1))
        m = self.smooth(x)
        z = K.reshape(self.trend(K.reshape(m, (B * N, HIST))) + self.rest(K.reshape(x - m, (B * N, HIST))), (B, N, 2 * len(H)))
        return z[..., :len(H)], z[..., len(H):]


class Conv(keras.Model):
    """Temporal convolutional network: residual blocks of causal convolutions with dilation 1, 2, 4, ... 64.

    Only the last output is used. It depends on every 2^k-th hour at block k, so each block keeps
    every second step and needs no dilation. The result is the same and takes far less time."""

    def __init__(self, width=32):
        super().__init__()
        self.inp, self.w = L.Dense(width), width
        self.conv = [L.Conv1D(width, 3, padding="causal", activation="relu") for _ in range(7)]
        self.norm = [L.LayerNormalization() for _ in range(7)]
        self.drop, self.cal = L.Dropout(.1), L.Dense(width)
        self.mix = L.Dense(D, activation="gelu")
        self.delta, self.logit = L.Dense(len(H), kernel_initializer="zeros"), L.Dense(len(H))

    def call(self, inp, training=False):
        x, c = inp[:2]
        B, N, V = K.shape(x)[0], K.shape(x)[1], x.shape[-1]
        z = self.inp(K.reshape(x, (B * N, HIST, V)))
        for conv, norm in zip(self.conv, self.norm):
            z = z + self.drop(conv(norm(z)), training=training)
            z = z[:, (z.shape[1] - 1) % 2::2]
        z = self.mix(K.reshape(z[:, -1], (B, N, self.w)) + self.cal(c)[:, None])
        return self.delta(z), self.logit(z)


def main(period, kind, seed, epochs, per_epoch, batch):
    t0 = time.time()
    keras.utils.set_random_seed(SEED + seed)
    times, ids, X, Y, near = cube(period)
    origin = pd.Series(times)
    masks = [(recent_masks if period == 2026 else split_masks)(origin, h) for h in H]
    now = X[:, :, 0]
    use = {k: np.stack([m[k] for m in masks], 1)[:, None] & np.isfinite(Y) & np.isfinite(now)[..., None] for k in masks[0]}
    hours = {k: np.flatnonzero(v.any((1, 2)) & (np.arange(len(times)) >= HIST - 1)) for k, v in use.items()}
    a = X[:, :, :][hours["train"][::5]]
    med = np.nanmedian(a, (0, 1))
    iqr = np.subtract(*np.nanpercentile(a, [75, 25], (0, 1))) + 1e-6
    miss = np.isnan(X)
    Z = np.concatenate([np.where(miss, 0, np.clip((X - med) / iqr, -8, 8)), miss], -1).astype("float16")
    del a, miss
    doy, hod = times.day_of_year.to_numpy() * 2 * np.pi / 365.25, times.hour.to_numpy() * 2 * np.pi / 24
    cal = np.stack([np.sin(doy), np.cos(doy), np.sin(hod), np.cos(hod)], 1).astype("float32")
    back = np.arange(HIST) - HIST + 1
    scale = float(np.nanmean(np.abs(Y[hours["train"][::5]] - now[hours["train"][::5]][..., None])))

    def data(t, part):
        x = Z[t[:, None] + back].transpose(0, 2, 1, 3).astype("float32")
        w = use[part][t]
        # a station can be attended to only if it has an AQI now; every station sees itself
        link = (near[None] & np.isfinite(now[t])[:, None]) | np.eye(len(ids), dtype=bool)[None]
        return x, cal[t], link, np.where(w, (np.nan_to_num(Y[t]) - np.nan_to_num(now[t])[..., None]) / scale, 0).astype("float32"), (np.nan_to_num(Y[t]) > LIMIT).astype("float32"), w.astype("float32")
    net = {"linear": Linear, "tcn": Conv}[kind]() if kind in ("linear", "tcn") else Net(len(VARS[period]), kind == "graph")
    steps = per_epoch // batch
    opt = keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(1e-5, steps * epochs, warmup_target=1.5e-3, warmup_steps=steps), weight_decay=1e-3, global_clipnorm=1.0)

    def loss(d, g, y, e, w):
        n = K.sum(w) + 1.0
        return K.sum(K.abs(d - y) * w) / n + K.sum(tf.nn.sigmoid_cross_entropy_with_logits(e, g) * w) / n

    @tf.function(reduce_retracing=True)
    def step(x, c, k, y, e, w):
        with tf.GradientTape() as tape:
            q = loss(*net([x, c, k], training=True), y, e, w)
        opt.apply_gradients(zip(tape.gradient(q, net.trainable_variables), net.trainable_variables))
        return q
    fwd = tf.function(lambda x, c, k: net([x, c, k], training=False), reduce_retracing=True)

    def predict(t, part):
        d, g, q, n = [], [], 0.0, 0.0
        for k in range(0, len(t), 32):
            x, c, link, y, e, w = data(t[k:k + 32], part)
            a, b = fwd(x, c, link)
            q, n = q + float(loss(a, b, y, e, w)) * (w.sum() + 1), n + w.sum() + 1
            d.append(a.numpy()); g.append(b.numpy())
        return np.concatenate(d), np.concatenate(g), q / n
    rng, best, wait = np.random.default_rng(seed), np.inf, 0
    for ep in range(epochs):
        t = rng.choice(hours["train"], min(per_epoch, len(hours["train"])), replace=False)
        q = [float(step(*data(t[k:k + batch], "train"))) for k in range(0, len(t) - batch + 1, batch)]
        v = predict(hours["gate"][::3], "gate")[2]
        print(f"epoch {ep} train {np.mean(q):.4f} gate {v:.4f} {time.time() - t0:.0f}s", flush=True)
        if v < best:
            best, wait, keep = v, 0, net.get_weights()
        else:
            wait += 1
            if wait == 5:
                break
    net.set_weights(keep)
    out = []
    for part in ("calib", "test"):
        t = hours[part]
        d, g, _ = predict(t, part)
        for j, h in enumerate(H):
            i, s = np.nonzero(use[part][t][..., j])
            out.append(pd.DataFrame({"StationId": ids[s], "Datetime": times[t[i]], "horizon": h, "part": part, "y": Y[t[i], s, j],
                                     "point": np.maximum(0, now[t[i], s] + d[i, s, j] * scale), "logit": g[i, s, j]}))
    p = pd.concat(out)
    p.to_parquet(f"data/deep_{period}_{kind}_s{seed}.parquet", index=False)
    print(p[p["part"] == "test"].groupby("horizon").apply(lambda d: np.abs(d["point"] - d["y"]).mean()).to_dict(), f"params {net.count_params()} done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, choices=(2019, 2026), required=True)
    ap.add_argument("--net", choices=("patch", "graph", "linear", "tcn"), default="patch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--per-epoch", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    main(a.period, a.net, a.seed, a.epochs, a.per_epoch, a.batch)
