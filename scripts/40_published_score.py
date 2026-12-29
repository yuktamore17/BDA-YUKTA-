"""Scores for the models of 39_published_models.py. The outcome is CPCB's published AQI unless a table says otherwise.

    python scripts/40_published_score.py --part main         # also: maps, windows, horizons, regions, warnings, final
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from aqi.severe import calibrate, murphy

SIMPLE = ["Climatology", "Persistence", "Logistic", "Additive"]
SEASONS = ["Winter", "Spring", "Monsoon", "Post-monsoon"]
BINS = 200


def sig(s):
    return 1 / (1 + np.exp(-s.astype(float)))


def season(t):
    m = pd.DatetimeIndex(t).month
    return np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8, 9])], SEASONS[:3], SEASONS[3])


def weekly(score, event, t, part, h, weeks=8, every=7):
    """Probability from a map refitted every `every` days on the last `weeks` weeks of outcomes that have arrived."""
    hour, test = t.astype("datetime64[h]").astype("int64"), part == "test"
    start, span, out = hour[test].min() // 24 * 24, weeks * 168, np.full(len(score), np.nan)
    for a in range(start, hour[test].max() + 1, every * 24):
        i = test & (hour >= a) & (hour < a + every * 24)
        fit = test & (hour + h <= a) & (hour + h > a - span)
        if a - start < span:
            fit |= ~test
        if i.any():
            out[i] = calibrate(score[fit], event[fit]).predict(score[i])
    return out


def read(job, h=24, tag=""):
    files = sorted(Path("data").glob(f"pub_{job}_20??Q?{tag}.parquet"))
    return [pd.read_parquet(f) for f in files]


def probabilities(parts, models, h=24, how=("own", "weekly"), truth="p", **k):
    """Probabilities for the test rows of every quarter. Columns: (model, map)."""
    def one(d):
        part, t, e = d["part"].to_numpy(), d["Datetime"].to_numpy(), (d[truth].to_numpy(float) > 300).astype(float)
        r = {}
        for m in models:
            s = d[m].to_numpy(float)
            if "own" in how:
                r[m, "own"] = sig(s[part == "test"])
            if "weekly" in how:
                r[m, "weekly"] = weekly(s, e, t, part, h, **k)[part == "test"]
        return pd.DataFrame(r).astype("float32"), d[part == "test"][["StationId", "City", "State", "Datetime", "p", "y", "pub", "aqi", "quarter"]]
    with ThreadPoolExecutor(2) as ex:
        out = list(ex.map(one, parts))
    return pd.concat([a for a, _ in out], ignore_index=True), pd.concat([b for _, b in out], ignore_index=True)


class Boot:
    """Weights for resampling weeks and cities together, so that neither hours of one week nor neighbouring stations count as independent."""

    def __init__(self, M, n=1000, seed=0):
        w, self.w = np.unique(M["Datetime"].to_numpy().astype("datetime64[D]").astype("int64") // 7, return_inverse=True)
        c, self.c = np.unique(M["City"].to_numpy().astype(str), return_inverse=True)
        self.shape, rng = (len(w), len(c)), np.random.default_rng(seed)
        self.W = rng.multinomial(len(w), np.full(len(w), 1 / len(w)), n).astype("float32")
        self.C = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), n).astype("float32")

    def cells(self, v, i=slice(None)):
        k = self.w[i] * self.shape[1] + self.c[i]
        return np.bincount(k, v, self.shape[0] * self.shape[1]).reshape(self.shape).astype("float32")

    def mean(self, v, i=None):
        """Mean, 95% interval and two-sided p value of a per-row quantity."""
        i = np.arange(len(self.w)) if i is None else i
        s, n = self.cells(v[i], i), self.cells(np.ones(len(i)), i)
        b = ((self.W @ s) * self.C).sum(1) / np.maximum(((self.W @ n) * self.C).sum(1), 1)
        return float(v[i].mean()), *(float(x) for x in np.percentile(b, [2.5, 97.5])), max(2 * min((b >= 0).mean(), (b <= 0).mean()), 1 / len(b))

    def curves(self, p, e):
        """Precision-recall area and calibration error with intervals, from forecasts sorted into equal bins."""
        o = np.argsort(p, kind="stable")
        b = np.empty(len(p), int)
        b[o] = np.arange(len(p)) * BINS // len(p)
        cell = self.w * self.shape[1] + self.c
        full = lambda v: np.bincount(cell * BINS + b, v, self.shape[0] * self.shape[1] * BINS).reshape(*self.shape, BINS).astype("float32")
        A = [full(v) for v in (np.ones(len(p)), e, p)]
        tot = [np.einsum("bw,bwk->bk", self.C, np.tensordot(self.W, a, (1, 0))) for a in A]

        def ap(n, hit):
            n, hit = np.cumsum(n[..., ::-1], -1), np.cumsum(hit[..., ::-1], -1)
            prec = hit / np.maximum(n, 1)
            return (np.diff(hit / np.maximum(hit[..., -1:], 1), prepend=0, axis=-1) * prec).sum(-1)

        def err(n, hit, q):
            return np.abs((hit - q).reshape(*n.shape[:-1], 20, BINS // 20).sum(-1)).sum(-1) / n.sum(-1)
        point = [a.sum((0, 1)) for a in A]
        r = {}
        for name, f, k in (("ap", ap, 2), ("ece", err, 3)):
            r[name] = float(f(*point[:k]))
            r[name + "_low"], r[name + "_high"] = np.percentile(f(*tot[:k]), [2.5, 97.5])
        return r


def table(P, e, B, pairs, i=None):
    """One row per model and map; seeds ("name|0", "name|1") are averaged."""
    names, rows, sq = {}, [], {}
    for c in P:
        names.setdefault((c[0].split("|")[0], c[1]), []).append(c)
    for k, cs in names.items():
        v = [(P[c].to_numpy(float) - e) ** 2 for c in cs]
        sq[k] = np.mean(v, 0)
        b = B.mean(sq[k], i)
        j = np.arange(len(e)) if i is None else i
        p = P[cs[0]].to_numpy(float)
        rows.append({"model": k[0], "map": k[1], "seeds": len(cs), "hours": len(j), "event_rate": e[j].mean(), "mean_prob": p[j].mean(), "brier": b[0], "brier_low": b[1], "brier_high": b[2], "seed_sd": np.std([x[j].mean() for x in v], ddof=1) if len(v) > 1 else np.nan, "skill": 1 - b[0] / (e[j].mean() * (1 - e[j].mean())), **murphy(p[j], e[j]), **(B.curves(p, e) if i is None else {})})
    R = pd.DataFrame(rows).set_index(["model", "map"])
    D = []
    for a, b in pairs:
        if a in sq and b in sq:
            x = B.mean(sq[a] - sq[b], i)
            D.append({"A": a[0], "A map": a[1], "B": b[0], "B map": b[1], "diff": x[0], "low95": x[1], "high95": x[2], "p": x[3], "relative": x[0] / (sq[b] if i is None else sq[b][i]).mean()})
    return R.reset_index(), pd.DataFrame(D), sq


W, O = "weekly", "own"
PAIRS = [(("All", W), ("6m", W)), (("All", O), ("6m", O)), (("All", W), ("All", O)), (("6m", W), ("6m", O)), (("All", W), ("All, computed", W)), (("All", O), ("All, computed", O)), (("All, capped", W), ("All", W)), *[(("All", W), (s, W)) for s in SIMPLE], (("Logistic", W), ("Persistence", W))]


def holm(p):
    o = np.argsort(p)
    r = np.empty(len(p))
    r[o] = np.minimum(1, np.maximum.accumulate(np.asarray(p)[o] * np.arange(len(p), 0, -1)))
    return r


def robustness(sq, M, e, B, out):
    """All years against the latest six months: by year, season, quarter, with each year left out, and with seasons weighted equally."""
    v, t = {m: sq["All", m] - sq["6m", m] for m in (O, W)}, M["Datetime"]
    y, s, q = t.dt.year.to_numpy(), season(t), M["quarter"].to_numpy()
    rows = []
    for by, g, inside in (("year", y, True), ("season", s, True), ("quarter", q, True), ("without year", y, False), ("without quarter", q, False)):
        for k in pd.unique(g):
            i = np.flatnonzero((g == k) == inside)
            for m in (O, W):
                x = B.mean(v[m], i)
                rows.append({"by": by, "group": k, "map": m, "hours": len(i), "event_rate": e[i].mean(), "All": sq["All", m][i].mean(), "6m": sq["6m", m][i].mean(), "diff": x[0], "low95": x[1], "high95": x[2], "share of gain": v[m][i].sum() / v[m].sum()})
    for m in (O, W):
        n = pd.Series(s).map(pd.Series(s).value_counts()).to_numpy()
        x = B.mean(v[m] * len(s) / n / 4)
        rows.append({"by": "seasons weighted equally", "group": "all", "map": m, "hours": len(s), "event_rate": np.nan, "All": np.mean(sq["All", m] * len(s) / n / 4), "6m": np.mean(sq["6m", m] * len(s) / n / 4), "diff": x[0], "low95": x[1], "high95": x[2], "share of gain": 1})
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).query("by != 'without quarter'").round(4).to_string())


def main_table(job):
    parts = read(job)
    seeds = [f"{a}|{s}" for a in ("All", "6m") for s in range(3)]
    models = [*seeds, "All, computed", *(["All, capped"] if job == "main" else ["Frozen Dec 2024"]), *SIMPLE]
    P, M = probabilities(parts, models)
    e, B = (M["p"].to_numpy(float) > 300).astype(float), Boot(M)
    R, D, sq = table(P, e, B, PAIRS + [(("Frozen Dec 2024", m), ("All", W)) for m in (O, W)])
    if job == "final":
        k = [((D["A"] == a) & (D["A map"] == W) & (D["B"] == b) & (D["B map"] == m)).idxmax() for a, b, m in (("All", "6m", W), ("All", "Logistic", W), ("All", "All", O))]
        D.loc[k, "hypothesis"] = [1, 2, 3]
        D.loc[k, "p_holm"] = holm(D.loc[k, "p"])
        g = np.where(M["Datetime"] < pd.Timestamp("2025-02-19"), "All stations, to 18 February 2025", "Unused stations, from 19 February 2025")
        S = pd.concat([table(P, e, B, PAIRS[:4] + PAIRS[7:11], np.flatnonzero(g == k))[1].assign(group=k, stations=M.loc[g == k, "StationId"].nunique(), hours=(g == k).sum()) for k in np.unique(g)])
        S.to_csv("results/final_by_part.csv", index=False)
        print(S.round(4).to_string())
    # the same forecasts against the AQI computed by the written rule
    ok = np.flatnonzero(np.isfinite(M["y"].to_numpy(float)))
    ey = (M["y"].to_numpy(float) > 300).astype(float)
    C = []
    for m in ("All|0", "6m|0", "All, computed", "Logistic"):
        for how in (O, W):
            C.append({"model": m.split("|")[0], "map": how, "hours": len(ok), "event_rate": ey[ok].mean(), "brier": ((P[m, how].to_numpy(float) - ey)[ok] ** 2).mean()})
    pd.DataFrame(C).to_csv(f"results/pub_{job}_computed_truth.csv", index=False)
    R.to_csv(f"results/pub_{job}.csv", index=False)
    D.to_csv(f"results/pub_{job}_differences.csv", index=False)
    wk = pd.DataFrame({"week": M["Datetime"].dt.to_period("W-SUN").dt.start_time, "observed": e, **{f"{m} {h}": P[f"{m}|0", h] for m in ("All", "6m") for h in (O, W)}})
    wk.groupby("week").mean().to_csv(f"results/pub_{job}_weekly.csv")
    print(R.round(4).to_string(), "\n", D.round(5).to_string(), "\n", pd.DataFrame(C).round(4).to_string())
    robustness(sq, M, e, B, f"results/pub_{job}_robustness.csv")


def maps():
    """Length and frequency of the recalibration, development data only."""
    parts, rows, ref = read("main"), [], {}
    for m in ("All|0", "6m|0", "Logistic"):
        P, M = probabilities(parts, [m], how=("own",))
        e, B = (M["p"].to_numpy(float) > 300).astype(float), Boot(M)
        rows.append({"model": m.split("|")[0], "weeks": 0, "every": 0, "brier": ((P[m, O] - e) ** 2).mean()})
        for w, d in ((8, 7), (2, 7), (4, 7), (12, 7), (8, 1), (8, 28)):
            Q, _ = probabilities(parts, [m], how=("weekly",), weeks=w, every=d)
            v = (Q[m, W].to_numpy(float) - e) ** 2
            ref.setdefault(m, v)
            x = B.mean(v - ref[m])
            rows.append({"model": m.split("|")[0], "weeks": w, "every": d, "brier": v.mean(), "diff": x[0], "low95": x[1], "high95": x[2]})
        print(pd.DataFrame(rows).round(5).to_string(), flush=True)
    pd.DataFrame(rows).to_csv("results/pub_maps.csv", index=False)


def windows():
    parts = [d[d["same"]].reset_index(drop=True) for d in read("windows")]
    names = ["3m", "6m", "9m", "12m", "24m", "12m, a year older"]
    P, M = probabilities(parts, [*names, *(f"{n}, same rate" for n in names)])
    e, B = (M["p"].to_numpy(float) > 300).astype(float), Boot(M)
    pairs = [((n + x, m), ("6m" + x, m)) for x in ("", ", same rate") for m in (O, W) for n in names if n != "6m"] + [(("12m", m), ("12m, a year older", m)) for m in (O, W)] + [(("12m", m), ("9m", m)) for m in (O, W)]
    R, D, _ = table(P, e, B, pairs)
    R.assign(stations=M["StationId"].nunique()).to_csv("results/pub_windows.csv", index=False)
    D.to_csv("results/pub_windows_differences.csv", index=False)
    print(R.round(4).to_string(), "\n", D.round(5).to_string())


def horizons():
    R, D = [], []
    for h in (6, 72):
        P, M = probabilities(read("horizons", tag=f"_h{h}"), ["All|0", "6m|0", *SIMPLE], h)
        e = (M["p"].to_numpy(float) > 300).astype(float)
        r, d, _ = table(P, e, Boot(M), PAIRS)
        R.append(r.assign(horizon=h))
        D.append(d.assign(horizon=h))
    pd.concat(R).to_csv("results/pub_horizons.csv", index=False)
    pd.concat(D).to_csv("results/pub_horizons_differences.csv", index=False)
    print(pd.concat(R).round(4).to_string(), "\n", pd.concat(D).round(5).to_string())


def regions():
    parts = [d[d["Region left out"].notna()].reset_index(drop=True) for d in read("regions")]
    P, M = probabilities(parts, ["With region", "Region left out"])
    M["region"] = np.concatenate([d.loc[d["part"] == "test", "region"] for d in parts])
    e, B, rows = (M["p"].to_numpy(float) > 300).astype(float), Boot(M), []
    for k in ["All", *np.unique(M["region"])]:
        i = np.flatnonzero((M["region"] == k) | (k == "All"))
        for m in (O, W):
            a, b = ((P[c, m].to_numpy(float) - e) ** 2 for c in ("Region left out", "With region"))
            x = B.mean(a - b, i)
            rows.append({"region": k, "map": m, "stations": M["StationId"].iloc[i].nunique(), "hours": len(i), "event_rate": e[i].mean(), "left out": a[i].mean(), "included": b[i].mean(), "diff": x[0], "low95": x[1], "high95": x[2]})
    pd.DataFrame(rows).to_csv("results/pub_regions.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())


def alarm(p, now, sid, t, cut, twice):
    """Alerts at hours that are not yet above 300; `twice` also asks for the forecast three hours earlier."""
    on = p > cut
    if twice:
        same = (sid[1:] == sid[:-1]) & (np.diff(t).astype("timedelta64[h]").astype(int) <= 6)
        on = on & np.r_[False, on[:-1] & same]
    return on & (now <= 300)


def episodes(e, sid, t):
    """Number of each run of high outcomes at a station; gaps of up to 12 h do not end a run. 0 = no episode."""
    i = np.flatnonzero(e > 0)
    k = np.zeros(len(e), int)
    new = np.r_[True, (sid[i][1:] != sid[i][:-1]) | (np.diff(t[i]).astype("timedelta64[h]").astype(int) > 12)]
    k[i] = np.cumsum(new)
    return k


def warnings():
    """Alerts for hours above 300 one day ahead. The threshold for each quarter comes from the four quarters before it."""
    P, M = probabilities(read("main"), ["All|0", "6m|0", "Logistic", "Persistence"], how=("weekly",))
    o = np.lexsort((M["Datetime"].to_numpy(), M["StationId"].to_numpy()))
    M, P = M.iloc[o].reset_index(drop=True), P.iloc[o].reset_index(drop=True)
    e, now = (M["p"].to_numpy(float) > 300).astype(int), M["pub"].fillna(M["aqi"]).to_numpy(float)
    sid, t, q = pd.factorize(M["StationId"])[0], M["Datetime"].to_numpy(), pd.PeriodIndex(M["quarter"], freq="Q")
    ep = episodes(e, sid, t)
    low, grid, rows = now <= 300, np.r_[np.arange(.01, .1, .01), np.arange(.1, .96, .05)], []
    qs = sorted(q.unique())[4:]
    use = np.isin(q, qs)
    # goals: an advisory costs little, so a miss counts 9 false alarms; an intervention costs a lot, so they count the same; best F1 in between
    for (m, _), p in P.items():
        p = p.to_numpy(float)
        for goal in ("advisory (1 miss = 9 false alarms)", "balanced (best F1)", "intervention (1 miss = 1 false alarm)"):
            for twice in (False, True):
                a, cuts = np.zeros(len(e), bool), []
                on = {c: alarm(p, now, sid, t, c, twice) for c in grid}
                for k in qs:
                    past = (q < k) & (q >= k - 4) & low
                    s = []
                    for c in grid:
                        x = on[c][past]
                        tp, fp, fn = (x & (e[past] > 0)).sum(), (x & (e[past] == 0)).sum(), (~x & (e[past] > 0)).sum()
                        s.append(2 * tp / max(2 * tp + fp + fn, 1) if "F1" in goal else -(fp + (9 if "9" in goal else 1) * fn))
                    cuts.append(grid[int(np.argmax(s))])
                    a |= on[cuts[-1]] & (q == k)
                i = use & low
                tp, fp, fn = (a & i & (e > 0)).sum(), (a & i & (e == 0)).sum(), (~a & i & (e > 0)).sum()
                all_ep, hit = np.unique(ep[i & (ep > 0)]), np.unique(ep[a & i & (ep > 0)])
                # an alert event is a run of alerts; it is false if no hour it warned of was high
                ae = episodes(a.astype(int), sid, t)
                true = np.unique(ae[a & (e > 0)])
                weeks = len(np.unique(sid[use] * 100_000 + t[use].astype("datetime64[D]").astype("int64") // 7))
                rows.append({"model": m.split("|")[0], "goal": goal, "two in a row": twice, "median threshold": np.median(cuts), "detected": tp / (tp + fn), "precision": tp / max(tp + fp, 1), "episodes": len(all_ep), "episodes detected": len(hit) / len(all_ep),
                             "alert events": ae.max(), "false alert events": 1 - len(true) / max(ae.max(), 1), "false alarm hours per station-week": 3 * fp / weeks, "false alert events per station-week": (ae.max() - len(true)) / weeks})
        print(m, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("results/pub_warnings.csv", index=False)
    print(R.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    a = ap.parse_args().part
    main_table(a) if a in ("main", "final") else {"maps": maps, "windows": windows, "horizons": horizons, "regions": regions, "warnings": warnings}[a]()
