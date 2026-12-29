"""Does the 2015-2018 model still work in 2026? Frozen vs retrained, weather and wind added."""
import argparse
import json
import time

import numpy as np
import pandas as pd

from aqi.config import ALPHA, SEED
from aqi.conformal import adaptive_offsets, cqr_score, hour_index, static_offsets
from aqi.experts import WideDeep, fit_lgb
from aqi.features import add_calendar, bucketize
from aqi.metrics import block_bootstrap_diff, interval_scores, scores
from aqi.recent import UPWIND, WEATHER, recent_masks
from aqi.splits import split_masks

INFO = {"StationId", "Agency", "Datetime", "y1", "y6", "y24", "y72", "aqi_full"}


def load(path, h):
    f = pd.read_parquet(path)
    X = add_calendar(f[[c for c in f if c not in INFO]], f["Datetime"], h)
    return f, X, f[f"y{h}"].to_numpy("float64"), X["aqi"].to_numpy("float64")


def main(h):
    t0 = time.time()
    f, X, y, now = load("data/era_recent.parquet", h)
    ok = np.isfinite(y)
    R = {k: np.flatnonzero(v & ok) for k, v in recent_masks(f["Datetime"], h).items()}
    fo, Xo, yo, no = load("data/era_old.parquet", h)
    M = split_masks(fo["Datetime"], h)
    O = {k: np.flatnonzero(M[k] & np.isfinite(yo)) for k in ("train", "gate", "calib")}
    # live forecasts start from each station's newest valid hour, if it is under a day old
    newest = f.groupby("StationId")["Datetime"].transform("max")
    live = np.flatnonzero(((f["Datetime"] == newest) & (newest > f["Datetime"].max() - pd.Timedelta(hours=24))).to_numpy())
    te = R["test"]
    ev = np.r_[te, live]
    base = list(Xo.columns)
    out = f.loc[ev, ["StationId", "Agency", "Datetime"]].assign(y=y[ev], aqi=now[ev]).reset_index(drop=True)
    out["Persistence"] = now[ev]
    res = lambda i: y[i] - now[i]
    fit = lambda cols, **k: fit_lgb(X[cols].iloc[R["train"]], res(R["train"]), X[cols].iloc[R["gate"]], res(R["gate"]), **k)
    frozen = lambda **k: fit_lgb(Xo.iloc[O["train"]], (yo - no)[O["train"]], Xo.iloc[O["gate"]], (yo - no)[O["gate"]], **k)
    add = lambda name, m, cols: out.__setitem__(name, np.maximum(0, now[ev] + m.predict(X[cols].iloc[ev])))
    sets = {"Retrained 2025-26": base, "+ weather": base + WEATHER, "+ weather + upwind": base + WEATHER + UPWIND}
    add("Frozen 2015-18", frozen(), base)
    for k, cols in sets.items():
        m = fit(cols)
        add(k, m, cols)
        print(h, k, round(time.time() - t0), flush=True)
    full = sets["+ weather + upwind"]
    c = np.abs(m.predict(X[full].iloc[te[::60]], pred_contrib=True)[:, :-1]).mean(0)
    pd.Series(c / c.sum(), full).sort_values(ascending=False).to_csv(f"results/recent_shap_h{h}.csv")
    ag, hr = f["Agency"].to_numpy(), (f["Datetime"] + pd.Timedelta(hours=h)).dt.hour.to_numpy()
    tr, ga = R["train"], R["gate"]
    n = WideDeep(SEED).fit(X[full].iloc[tr], ag[tr], hr[tr], res(tr), X[full].iloc[ga], ag[ga], hr[ga], res(ga))
    out["Wide & Deep (full)"] = np.maximum(0, now[ev] + n.predict(X[full].iloc[ev], ag[ev], hr[ev]))
    out["Hybrid (full)"] = (out["+ weather + upwind"] + out["Wide & Deep (full)"]) / 2
    print(h, "neural", round(time.time() - t0), flush=True)

    # ---- 90 % intervals: each model calibrated only on its own era, before July 2026
    q = (ALPHA / 2, 1 - ALPHA / 2)
    qr = [fit(full, objective="quantile", alpha=a, rounds=400) for a in q]
    qo = [frozen(objective="quantile", alpha=a, rounds=400) for a in q]
    rows, clock = [], hour_index(f["Datetime"])
    nt = len(te)
    for tag, qs, cols, XX, yy, nn, cal, clk in (
            ("Retrained", qr, full, X, y, now, R["calib"], clock),
            ("Frozen", qo, base, Xo, yo, no, O["calib"], hour_index(fo["Datetime"]))):
        def band(XX, nn, i):
            p = np.sort(np.column_stack([nn[i] + m.predict(XX[cols].iloc[i]) for m in qs]), axis=1)
            return p[:, 0], p[:, 1]
        cl, cu = band(XX, nn, cal)
        sc, rc = cqr_score(yy[cal], cl, cu), bucketize(nn[cal])
        lo, hi = band(X, now, ev)
        s, r = cqr_score(y[ev], lo, hi), bucketize(now[ev])
        pooled, regime = static_offsets(sc, rc * 0, ALPHA), static_offsets(sc, rc, ALPHA)
        half = clk[cal] < np.median(clk[cal])               # step size: later calibration half
        start = static_offsets(sc[half], rc[half], ALPHA)
        def loss(lr):
            o = adaptive_offsets(sc[~half], rc[~half], clk[cal][~half], h, start, ALPHA, lr)
            return interval_scores(yy[cal][~half], np.maximum(0, cl[~half] - o), cu[~half] + o, ALPHA)["winkler"]
        lr = min((0.25, 0.5, 1, 2, 4), key=loss)
        for name, off in (("static", pooled[r * 0]), ("adaptive", adaptive_offsets(
                s, r, clock[ev], h, regime, ALPHA, lr, mask=np.arange(len(ev)) < nt))):
            l, u = np.maximum(0, lo - off), np.maximum(0, hi + off)
            out[f"lo|{tag}, {name}"], out[f"hi|{tag}, {name}"] = l, u
            worst = max(abs(((y[ev] >= l) & (y[ev] <= u))[:nt][r[:nt] == k].mean() - .9) for k in np.unique(r[:nt]))
            rows.append({"horizon": h, "model": tag, "margin": name, "lr": lr, "worst_category_gap": worst,
                         **interval_scores(y[te], l[:nt], u[:nt], ALPHA)})
    out["live"] = np.arange(len(out)) >= nt
    pd.DataFrame(rows).to_csv(f"results/recent_interval_h{h}.csv", index=False)
    P = out[~out["live"]]
    models = ["Persistence", "Frozen 2015-18", *sets, "Wide & Deep (full)", "Hybrid (full)"]
    pd.DataFrame([{"horizon": h, "model": k, **scores(P["y"], P[k])} for k in models]).to_csv(f"results/recent_point_h{h}.csv", index=False)
    pairs = [("Frozen 2015-18", "Persistence"), ("Retrained 2025-26", "Frozen 2015-18"), ("+ weather", "Retrained 2025-26"),
             ("+ weather + upwind", "+ weather"), ("Hybrid (full)", "+ weather + upwind"), ("Hybrid (full)", "Frozen 2015-18")]
    pd.DataFrame([{"horizon": h, "A": a, "B": b, **dict(zip(("diff", "low", "high"), block_bootstrap_diff(
        P["y"].to_numpy(float), P[a], P[b], P["Datetime"].to_numpy())))} for a, b in pairs]).to_csv(f"results/recent_significance_h{h}.csv", index=False)
    out.to_parquet(f"data/recent_pred_h{h}.parquet")
    json.dump({k: int(len(v)) for k, v in R.items()} | {"old_train": int(len(O["train"]))}, open(f"results/recent_info_h{h}.json", "w"))
    print(pd.read_csv(f"results/recent_point_h{h}.csv").round(3).to_string(), "\n", pd.DataFrame(rows).round(3).to_string(), f"\nh={h} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, required=True)
    main(ap.parse_args().horizon)
