"""Models trained on CPCB's published AQI (PROTOCOL.md, "Checks added after the third review").

    python scripts/39_published_models.py --job main            # also: windows, horizons, regions, final
    python scripts/39_published_models.py --job windows --part 0 --parts 2

Every job writes raw scores (log-odds) per quarter to data/pub_<job>_<quarter>.parquet; 40_published_score.py scores them.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from aqi.config import SEED
from aqi.experts import LGB_PARAMS
from aqi.features import add_calendar

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")
SIZE, SIZE_ALL, LIMIT = 250_000, 500_000, 300
DEV, FINAL = pd.period_range("2020Q3", "2024Q4", freq="Q"), pd.period_range("2025Q1", "2026Q4", freq="Q")
KEEP = ["StationId", "Datetime", "State", "City", "first", "sealed", *(f"{a}{h}" for a in "yp" for h in (6, 24, 72))]
MONDAY = pd.Timestamp("2018-01-01")
REGIONS = {"Northern plain": ["Delhi", "Haryana", "Punjab", "Chandigarh", "Uttar Pradesh", "Bihar", "West Bengal"], "Himalaya": ["Himachal Pradesh", "Uttarakhand", "Jammu and Kashmir", "Jammu & Kashmir", "Ladakh", "Sikkim"],
           "West": ["Rajasthan", "Gujarat", "Maharashtra", "Goa", "Dadra and Nagar Haveli", "Daman and Diu"], "Centre and east": ["Madhya Pradesh", "Chhattisgarh", "Odisha", "Jharkhand"],
           "South": ["Karnataka", "Kerala", "Tamil Nadu", "Andhra Pradesh", "Telangana", "Puducherry", "Andaman and Nicobar"], "North-east": ["Assam", "Meghalaya", "Manipur", "Mizoram", "Nagaland", "Tripura", "Arunachal Pradesh"]}
HISTORY = ["pub", "pub_lag3", "pub_lag6", "pub_lag24", "pub_lag48", "pub_lag72", "pub_lag168", "pub_mean24", "pub_mean72", "pub_max24", "aqi", "aqi_mean24", "aqi_mean72", "hour_sin", "hour_cos", "month_sin", "month_cos"]


def region(state):
    where = {s: r for r, L in REGIONS.items() for s in L}
    return state.map(where).fillna("Other")


def load(h, final=False):
    t = pd.read_parquet("data/published_dev.parquet").assign(sealed=False)
    if final:
        t = pd.concat([t, pd.read_parquet("data/published_final.parquet")], ignore_index=True)
    num = t[[c for c in t if c not in KEEP]]
    meta = t[[c for c in KEEP if c in t]].copy()
    del t
    return meta, add_calendar(num, meta["Datetime"], h)


def split(origin, start, end, h):
    """Rows with origin and outcome in the window; every fifth calendar week is held out, the same weeks for every window."""
    out = origin + pd.Timedelta(hours=h)
    held, held1 = (((x - MONDAY) // pd.Timedelta(days=7) % 5 == 4).to_numpy() for x in (origin, out))
    ok = ((origin >= start) & (out < end)).to_numpy() & (held == held1)
    return ok & ~held, ok & held


def back(q, n):
    return q.start_time - pd.DateOffset(months=n)


def classifier(X, e, Xv, ev, seed, w=None, wv=None):
    m = lgb.LGBMClassifier(n_estimators=800, **{**LGB_PARAMS, "learning_rate": .05, "num_leaves": 63, "random_state": seed})
    return m.fit(X, e, sample_weight=w, eval_set=[(Xv, ev)], eval_sample_weight=None if w is None else [wv], eval_metric="binary_logloss", callbacks=[lgb.early_stopping(50, verbose=False)])


def draw(rng, rows, n):
    return np.sort(rng.choice(rows, n, replace=False)) if len(rows) > n else rows


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


class Simple:
    """Four simple probability forecasts, fitted on the same rows as the main model."""

    def __init__(self, X, e, meta, rows, rng):
        self.cols = [c for c in HISTORY if c in X]
        A = X[self.cols].iloc[rows]
        self.med = A.median()
        now = X["pub"].fillna(X["aqi"]).to_numpy()
        self.iso = IsotonicRegression(y_min=1e-5, y_max=1, out_of_bounds="clip").fit(now[rows], e[rows])
        self.log = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(A.fillna(self.med), e[rows])
        few = draw(rng, rows, 150_000)
        self.add = make_pipeline(SplineTransformer(n_knots=6, degree=3, knots="quantile"), StandardScaler(), LogisticRegression(max_iter=300, C=.1)).fit(X[self.cols].iloc[few].fillna(self.med), e[few])
        k = pd.DataFrame({"s": meta["StationId"].to_numpy()[rows], "q": self.season(meta)[rows], "e": e[rows]})
        self.all = k.groupby("q")["e"].mean()
        g = k.groupby(["s", "q"])["e"].agg(["sum", "size"])
        self.rate = (g["sum"] + 100 * self.all.reindex(g.index.get_level_values(1)).to_numpy()) / (g["size"] + 100)       # shrunk to the season's mean

    @staticmethod
    def season(meta):
        return (meta["Datetime"].dt.month.to_numpy() % 12) // 3

    def predict(self, X, meta, i):
        A, q = X[self.cols].iloc[i].fillna(self.med), self.season(meta)[i]
        r = self.rate.reindex(pd.MultiIndex.from_arrays([meta["StationId"].to_numpy()[i], q])).to_numpy()
        r = np.where(np.isnan(r), self.all.reindex(q).fillna(0).to_numpy(), r)
        now = X["pub"].fillna(X["aqi"]).to_numpy()[i]
        return {"Climatology": logit(r), "Persistence": logit(self.iso.predict(now)), "Logistic": self.log.decision_function(A), "Additive": self.add.decision_function(A)}


def run(job, part, parts, quarters=None):
    t0 = time.time()
    hs = (6, 72) if job == "horizons" else (24,)
    Q = FINAL if job == "final" else pd.period_range("2024Q1", "2024Q4", freq="Q") if job == "regions" else DEV
    log = Path(f"results/train_log_{job}_{part}.jsonl")
    old = None
    for h in hs:
        meta, X = load(h, job == "final")
        P, Y, T = meta[f"p{h}"].to_numpy("float64"), meta[f"y{h}"].to_numpy("float64"), meta["Datetime"]
        e, ey, has, hasy = (P > LIMIT).astype(float), (Y > LIMIT).astype(float), np.isfinite(P), np.isfinite(Y)
        per, area, sid = T.dt.to_period("Q"), region(meta["State"]).to_numpy(), pd.factorize(meta["StationId"])[0]
        print(f"loaded {len(meta):,} rows, {X.shape[1]} inputs, {time.time() - t0:.0f}s", flush=True)
        for k, q in list(enumerate(Q))[part::parts]:
            if quarters and str(q) not in quarters:
                continue
            rng = np.random.default_rng(SEED + k)
            W = {"All": split(T, MONDAY, q.start_time, h), "6m": split(T, back(q, 6), q.start_time, h)}
            test = (per == q).to_numpy() & has & (meta["sealed"].to_numpy() if job == "final" else True)
            cal = W["6m"][1] & has
            ev = np.r_[np.flatnonzero(cal), np.flatnonzero(test)]
            out = meta.iloc[ev][["StationId", "Datetime", "State", "City"]].assign(part=np.repeat(["calib", "test"], [cal.sum(), test.sum()]), p=P[ev].astype("float32"), y=Y[ev].astype("float32"), pub=X["pub"].to_numpy()[ev], aqi=X["aqi"].to_numpy()[ev], quarter=str(q))
            rows, info = {}, []

            def fit(name, tr, ga, target, seed=SEED, Z=X, w=None, wv=None):
                a = time.time()
                m = classifier(Z.iloc[tr], target[tr], Z.iloc[ga], target[ga], seed, w, wv)
                rows[name] = m.predict(Z.iloc[ev], raw_score=True).astype("float32")
                info.append({"job": job, "h": h, "quarter": str(q), "model": name, "rows": len(tr), "stations": len(np.unique(sid[tr])), "rate": float(target[tr].mean()), "rounds": int(m.best_iteration_), "seconds": round(time.time() - a, 1)})
                return m

            pick = lambda w, n, ok: (draw(rng, np.flatnonzero(W[w][0] & ok), n), draw(rng, np.flatnonzero(W[w][1] & ok), n // 4))
            if job in ("main", "final", "horizons"):
                D, A = pick("All", SIZE_ALL, has), pick("6m", SIZE, has)
                for s in range(1 if job == "horizons" else 3):
                    m = fit(f"All|{s}", *D, e, SEED + s)
                    fit(f"6m|{s}", *A, e, SEED + s)
                    if job == "final" and s == 0:
                        old = old or m
                        rows["Frozen Dec 2024"] = old.predict(X.iloc[ev], raw_score=True).astype("float32")
                a = time.time()
                rows.update({n: v.astype("float32") for n, v in Simple(X, e, meta, D[0], rng).predict(X, meta, ev).items()})
                info.append({"job": job, "h": h, "quarter": str(q), "model": "simple methods", "seconds": round(time.time() - a, 1)})
            if job in ("main", "final"):
                fit("All, computed", *pick("All", SIZE_ALL, hasy), ey)
            if job == "main":
                cap = X.assign(**{c: X[c].clip(upper=500) for c in X if c.startswith("pub")})
                fit("All, capped", *D, e, Z=cap)
            if job == "windows":
                w = {f"{n}m": split(T, back(q, n), q.start_time, h) for n in (3, 6, 9, 12, 24)} | {"12m, a year older": split(T, back(q, 24), back(q, 12), h)}
                n = pd.DataFrame({k: pd.Series(sid[v[0] & has]).value_counts() for k, v in w.items()}).dropna().min(axis=1).astype(int)       # same stations, same rows per station
                n = n[n >= 100]
                for name, (tr, ga) in w.items():
                    i = np.flatnonzero(tr & has)
                    i = pd.Series(i).groupby(sid[i]).apply(lambda g: g.sample(n[g.name], random_state=SEED + k) if g.name in n.index else g[:0]).to_numpy()
                    i, j = np.sort(i), np.flatnonzero(ga & has & np.isin(sid, n.index))
                    fit(name, i, j, e)
                    if name == "3m":
                        out["same"] = np.isin(sid[ev], n.index)
                    r24 = w["24m"][0] & has & np.isin(sid, n.index)
                    r, p0 = e[r24].mean(), e[i].mean()
                    f = r * (1 - p0) / max(p0 * (1 - r), 1e-9) if p0 > 0 else 1.
                    fit(name + ", same rate", i, j, e, w=np.where(e[i] > 0, f, 1.), wv=np.where(e[j] > 0, f, 1.))
            if job == "regions":
                D = pick("All", SIZE_ALL, has)
                fit("With region", *D, e)
                score = np.full(len(ev), np.nan, "float32")
                for r in np.unique(area):
                    here = area[ev] == r
                    if here.sum() and r != "Other":
                        fit(r, *pick("All", SIZE_ALL, has & (area != r)), e)
                        score[here] = rows.pop(r)[here]
                rows["Region left out"], out["region"] = score, area[ev]
            tag = f"{q}" if job != "horizons" else f"{q}_h{h}"
            out.assign(**rows).to_parquet(f"data/pub_{job}_{tag}.parquet", index=False)
            with log.open("a") as f:
                f.writelines(json.dumps(x) + "\n" for x in info)
            print(tag, len(ev), " ".join(f"{x['model']}:{x.get('rounds', '')}/{x['seconds']}s" for x in info), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=("main", "windows", "horizons", "regions", "final"), required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--quarters", nargs="*")
    a = ap.parse_args()
    run(a.job, a.part, a.parts, a.quarters)
