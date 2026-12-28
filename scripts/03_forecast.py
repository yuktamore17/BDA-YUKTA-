"""Train every forecaster for one horizon and save its test predictions."""
import argparse
import json
import time

import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.experts import WideDeep, fit_lgb
from aqi.features import add_calendar, feature_columns
from aqi.gate import RegimeGate, global_weights
from aqi.metrics import scores
from aqi.splits import split_masks


def load(h):
    f = pd.read_parquet("data/features.parquet")
    f = f[f[f"y{h}"].notna()].reset_index(drop=True)
    X = add_calendar(f[feature_columns(f)], f["Datetime"], h)
    return f[["StationId", "State", "Datetime"]], X, f[f"y{h}"].to_numpy("float64"), split_masks(f["Datetime"], h)


def climatology(meta, y, tr, h):
    t = meta["Datetime"] + pd.Timedelta(hours=h)
    k = pd.DataFrame({"s": meta["State"], "m": t.dt.month, "h": t.dt.hour, "y": y})
    c = k[tr].groupby(["s", "m", "h"])["y"].median().rename("c")
    b = k[tr].groupby(["m", "h"])["y"].median().rename("b")
    k = k.join(c, on=["s", "m", "h"]).join(b, on=["m", "h"])
    return k["c"].fillna(k["b"]).to_numpy()


def main(h, seeds, tuning_only=False):
    t0 = time.time()
    meta, X, y, M = load(h)
    now = X["aqi"].to_numpy("float64")
    tr, ga, ca, te = (np.flatnonzero(M[k]) for k in ("train", "gate", "calib", "test"))
    hour = (meta["Datetime"] + pd.Timedelta(hours=h)).dt.hour.to_numpy()
    st = meta["State"].to_numpy()
    pred = {"Persistence": now, "Climatology": climatology(meta, y, M["train"], h)}
    info = {"horizon": h, "n": {k: int(v.sum()) for k, v in M.items()}, "weights": [], "rounds": []}
    out = meta.iloc[te].copy()
    out["y"], out["aqi"] = y[te], now[te]
    rows = [{"model": k, "seed": 0, **scores(y[te], v[te])} for k, v in pred.items()]
    for k, v in pred.items():
        out[k] = v[te]
    for s in range(seeds):
        # early stopping uses the gate blocks; calibration blocks stay untouched
        m = fit_lgb(X.iloc[tr], y[tr] - now[tr], X.iloc[ga], y[ga] - now[ga], random_state=SEED + s)
        n = WideDeep(SEED + s).fit(X.iloc[tr], st[tr], hour[tr], y[tr] - now[tr],
                                   X.iloc[ga], st[ga], hour[ga], y[ga] - now[ga])
        info["rounds"].append(m.best_iteration_)
        P = {}
        if s == 0:                                  # held-out H1-2019 forecasts, for online tuning
            c = meta.iloc[ca].assign(y=y[ca], aqi=now[ca], Persistence=now[ca], Climatology=pred["Climatology"][ca])
            c["LightGBM"] = np.maximum(0, now[ca] + m.predict(X.iloc[ca]))
            c["Wide & Deep"] = np.maximum(0, now[ca] + n.predict(X.iloc[ca], st[ca], hour[ca]))
            c.to_parquet(f"data/calib_h{h}.parquet")
            if tuning_only:
                return
        for k, i in (("ga", ga), ("te", te)):
            P[k] = np.maximum(0, np.column_stack([
                now[i], now[i] + m.predict(X.iloc[i]), now[i] + n.predict(X.iloc[i], st[i], hour[i])]))
        w = global_weights(P["ga"], y[ga])
        gate = RegimeGate(SEED + s).fit(X.iloc[ga], P["ga"], y[ga])
        g, W = gate.predict(X.iloc[te], P["te"])
        res = {"LightGBM": P["te"][:, 1], "Wide & Deep": P["te"][:, 2],
               "Equal average": P["te"][:, 1:].mean(1), "Global weight": P["te"] @ w, "Regime gate": g}
        info["weights"].append(w.tolist())
        for k, v in res.items():
            rows.append({"model": k, "seed": s, **scores(y[te], v)})
            if s == 0:
                out[k] = v
        if s == 0:
            for j, k in enumerate(("w_pers", "w_lgb", "w_wd")):
                out[k] = W[:, j]
            c = m.predict(X.iloc[te[::50]], pred_contrib=True)[:, :-1]
            pd.Series(np.abs(c).mean(0), X.columns).sort_values(ascending=False).to_csv(f"results/shap_h{h}.csv")
        print(f"h={h} seed={s} {time.time() - t0:.0f}s", {k: round(np.abs(v - y[te]).mean(), 2) for k, v in res.items()}, flush=True)

    pd.DataFrame(rows).assign(horizon=h).to_csv(f"results/point_h{h}.csv", index=False)
    num = out.select_dtypes("float64").columns
    out[num] = out[num].astype("float32")
    out.to_parquet(f"data/pred_h{h}.parquet")
    json.dump(info, open(f"results/info_h{h}.json", "w"), indent=1)
    print(f"h={h} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tuning-only", action="store_true", help="only refresh data/calib_h*.parquet")
    a = ap.parse_args()
    main(a.horizon, a.seeds, a.tuning_only)
