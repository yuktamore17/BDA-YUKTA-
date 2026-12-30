"""Season-anchored correction (aqi/anchor.py) for models that have not seen the coming season. See PROTOCOL.md.

    python scripts/46_season_anchor.py --part dev --horizon 24      # also 6, 72, and --part windows
    python scripts/46_season_anchor.py --part winter --horizon 24   # planned tests; also 72, and --part final
    python scripts/46_season_anchor.py --part summary               # Holm's correction over the planned tests
"""
import argparse
import importlib
import json

import numpy as np
import pandas as pd

from aqi.anchor import Anchor, anchored, coverage, label_shift

S = importlib.import_module("40_published_score")
M = importlib.import_module("39_published_models")
STRENGTH = {6: .2, 24: .3, 72: .6}
GRID = (.1, .2, .3, .4, .5, .6, .8, 1.)
DAY = np.timedelta64(1, "D")
BOARDS = {"DPCC": "Delhi", "HSPCB": "Haryana", "TSPCB": "Telangana", "UPPCB": "Uttar Pradesh", "MPCB": "Maharashtra", "APPCB": "Andhra Pradesh", "JSPCB": "Jharkhand", "PPCB": "Punjab", "OSPCB": "Odisha", "BSPCB": "Bihar", "RSPCB": "Rajasthan",
          "WBPCB": "West Bengal", "MPPCB": "Madhya Pradesh", "GPCB": "Gujarat", "Kerala PCB": "Kerala", "Birla Cement": "Madhya Pradesh", "Ambuja Cements": "Punjab", "IPCA Lab": "Madhya Pradesh", "KSPCB": "Karnataka", "TNPCB": "Tamil Nadu", "APCB": "Assam",
          "NPCB": "Nagaland", "KJS Cements": "Madhya Pradesh", "CPCC": "Chandigarh"}
CITIES = {"Bengaluru": "Karnataka", "Chennai": "Tamil Nadu", "Lucknow": "Uttar Pradesh", "UP": "Uttar Pradesh", "Gurugram": "Haryana", "Mumbai": "Maharashtra", "Pune": "Maharashtra"}


def rates(h, truth="p", final=False):
    """Event counts by region and day. truth: p = published AQI, y = computed AQI."""
    files = ["data/published_dev.parquet", *(["data/published_final.parquet"] if final else [])]
    t = pd.concat([pd.read_parquet(f, columns=["Datetime", "State", f"{truth}{h}"]) for f in files], ignore_index=True)
    v = t[f"{truth}{h}"].to_numpy(float)
    return Anchor(t["Datetime"].to_numpy(), M.region(t["State"]).to_numpy(), np.where(np.isfinite(v), v > 300, np.nan))


def window(q, months):
    return M.back(q, months).to_datetime64(), q.start_time.to_datetime64() - DAY


def one_quarter(d, A, models, h, months):
    """Test rows of one quarter: outcome, meta data and probabilities under every correction."""
    q, part = pd.Period(d["quarter"].iloc[0]), d["part"].to_numpy()
    te, e, t = part == "test", (d["p"] > 300).to_numpy(float), d["Datetime"].to_numpy()
    g, w, P = M.region(d["State"]).to_numpy(), window(q, months), {}
    for m in models:
        z = d[m].to_numpy(float)
        P[m, "own"], P[m, "weekly"] = S.sig(z[te]), S.weekly(z, e, t, part, h)[te]
        a = anchored(z, t, g, A, w, STRENGTH[h])
        P[m, "anchored"] = S.sig(a[te])
        P[m, "anchored, weekly"] = S.weekly(np.where(te, a, z), e, t, part, h)[te]
    return e[te], d.loc[te, ["Datetime", "City", "State", "quarter"]], pd.DataFrame(P)


def compare(e, meta, P, pairs):
    """Brier scores averaged over seeds, and paired differences with weeks and cities resampled together."""
    B, names, sq = S.Boot(meta), {}, {}
    for c in P:
        names.setdefault((c[0].split("|")[0], c[1]), []).append(c)
    for k, cs in names.items():
        sq[k] = np.mean([(P[c].to_numpy(float) - e) ** 2 for c in cs], 0)
    R = pd.DataFrame([{"model": k[0], "map": k[1], "hours": len(e), "event_rate": e.mean(), "mean_prob": np.mean([P[c].mean() for c in names[k]]), "brier": v.mean(), **S.murphy(P[names[k][0]].to_numpy(float), e)} for k, v in sq.items()])
    D = pd.DataFrame([{"A": " ".join(a), "B": " ".join(b), **dict(zip(("diff", "low95", "high95", "p"), B.mean(sq[a] - sq[b]))), "relative": (sq[a] - sq[b]).mean() / sq[b].mean()} for a, b in pairs if a in sq and b in sq])
    return R, D, sq


def dev(h):
    A, tag = rates(h), "" if h == 24 else f"_h{h}"
    parts = S.read("main" if h == 24 else "horizons", h, tag)
    seeds = [c for c in parts[0] if c.startswith("6m|")]
    out = [one_quarter(d, A, seeds, h, 6) for d in parts]
    e, meta, P = (np.concatenate([o[0] for o in out]), *(pd.concat([o[k] for o in out], ignore_index=True) for k in (1, 2)))
    P["All|0", "own"] = np.concatenate([S.sig(d.loc[d["part"] == "test", "All|0"].to_numpy(float)) for d in parts])
    pairs = [(("6m", "anchored"), ("6m", "own")), (("6m", "anchored"), ("6m", "weekly")), (("6m", "anchored, weekly"), ("6m", "weekly")), (("6m", "anchored"), ("All", "own"))]
    grid = []
    for d in parts:
        te, q = (d["part"] == "test").to_numpy(), pd.Period(d["quarter"].iloc[0])
        z, y, t, g, w = d["6m|0"].to_numpy(float)[te], (d["p"] > 300).to_numpy(float)[te], d["Datetime"].to_numpy()[te], M.region(d["State"]).to_numpy()[te], window(q, 6)
        r = {"quarter": str(q), "hours": te.sum(), "event_rate": y.mean(), "coverage": coverage(np.unique(t.astype("datetime64[D]")), w).mean(), "own": np.mean((S.sig(z) - y) ** 2), "All": np.mean((S.sig(d["All|0"].to_numpy(float)[te]) - y) ** 2)}
        a = anchored(z, t, g, A, w) - z
        r |= {"shift": a.mean(), **{f"s={s}": np.mean((S.sig(z + s * a) - y) ** 2) for s in GRID}}
        full = anchored(z, t, g, A, w, 1., gate=False, up=False)
        r["textbook (s=1, both ways)"] = np.mean((S.sig(full) - y) ** 2)
        r["label shift (EM)"] = np.mean((S.sig(label_shift(z, t, A.overall(*w))) - y) ** 2)
        grid.append(r)
    G = pd.DataFrame(grid)
    G.to_csv(f"results/anchor_dev_quarters_h{h}.csv", index=False)
    late = (meta["quarter"] != "2020Q4").to_numpy()
    for name, i in (("", slice(None)), ("_without_2020Q4", late)):
        R, D, _ = compare(e[i], meta[i].reset_index(drop=True), P[i].reset_index(drop=True), pairs)
        R.to_csv(f"results/anchor_dev_h{h}{name}.csv", index=False)
        D.to_csv(f"results/anchor_dev_h{h}{name}_differences.csv", index=False)
        print(h, name, "\n", R.round(4).to_string(), "\n", D.round(5).to_string())
    c = [x for x in G if x not in ("quarter", "hours", "event_rate", "coverage", "shift")]
    print((G[c].mul(G["hours"], axis=0).sum() / G["hours"].sum()).round(5).to_string())


def windows():
    A, rows = rates(24), []
    for d in S.read("windows"):
        q, te = pd.Period(d["quarter"].iloc[0]), ((d["part"] == "test") & d["same"]).to_numpy()
        y, t, g = (d["p"] > 300).to_numpy(float)[te], d["Datetime"].to_numpy()[te], M.region(d["State"]).to_numpy()[te]
        for n in (3, 6, 9, 12, 24):
            z, w = d[f"{n}m"].to_numpy(float)[te], window(q, n)
            b = lambda v: np.mean((S.sig(v) - y) ** 2)
            rows.append({"quarter": str(q), "months": n, "hours": te.sum(), "event_rate": y.mean(), "coverage": coverage(np.unique(t.astype("datetime64[D]")), w).mean(), "shift": (anchored(z, t, g, A, w) - z).mean(), "own": b(z), "anchored": b(anchored(z, t, g, A, w, STRENGTH[24]))})
    R = pd.DataFrame(rows)
    R.to_csv("results/anchor_windows.csv", index=False)
    print(R.groupby("months")[["own", "anchored"]].apply(lambda x: x.mul(R.loc[x.index, "hours"], axis=0).sum() / R.loc[x.index, "hours"].sum()).round(5))


def places(ids):
    st, out = json.load(open("data/recent_stations.json")), {}
    for i in ids:
        place, board = st[str(i)]["name"].rsplit(" - ", 1)
        city, board = place.replace(",", ", ").split(", ")[-1].strip(), board.strip()
        out[i] = (city, CITIES.get(city, "Delhi" if "Delhi" in city else None) if board in ("CPCB", "IMD", "IITM") else BOARDS[board])
        assert out[i][1], st[str(i)]
    return out


def winter(h):
    d, A = pd.read_parquet(f"data/winter_h{h}.parquet"), rates(h, "y", final=True)
    where = places(d["StationId"].unique())
    d["City"], d["State"] = d["StationId"].map(lambda i: where[i][0]), d["StationId"].map(lambda i: where[i][1])
    part, t, e = d["part"].to_numpy(), d["Datetime"].to_numpy(), (d["y"] > 300).to_numpy(float)
    te, g, w, P = part == "test", M.region(d["State"]).to_numpy(), (np.datetime64("2025-02-19"), np.datetime64("2025-08-01")), {}
    for s in range(3):
        z, m = d[f"+ weather forecasts|{s}"].to_numpy(float), f"Classifier|{s}"
        a = anchored(z, t, g, A, w, STRENGTH[h])
        P[m, "own"], P[m, "anchored"], P[m, "weekly"] = S.sig(z[te]), S.sig(a[te]), S.weekly(z, e, t, part, h)[te]
        P[m, "anchored, weekly"] = S.weekly(np.where(te, a, z), e, t, part, h)[te]
        if f"Risk model 2015-18|{s}" in d:
            P[f"2015-18|{s}", "own"] = S.sig(d[f"Risk model 2015-18|{s}"].to_numpy(float)[te])
    P, meta = pd.DataFrame(P), d.loc[te, ["Datetime", "City"]].reset_index(drop=True)
    C = "Classifier"
    R, D, _ = compare(e[te], meta, P, [((C, "anchored"), (C, "own")), ((C, "anchored"), (C, "weekly")), ((C, "anchored, weekly"), (C, "weekly")), ((C, "anchored"), ("2015-18", "own"))])
    R.to_csv(f"results/anchor_winter_h{h}.csv", index=False)
    D.to_csv(f"results/anchor_winter_h{h}_differences.csv", index=False)
    if h == 24:
        k = meta["Datetime"].dt.to_period("W-SUN").dt.start_time
        pd.DataFrame({"observed": e[te], **{m: P[f"{C}|0", m] for m in ("own", "anchored", "weekly")}}).groupby(k.to_numpy()).mean().rename_axis("week").to_csv("results/anchor_winter_weekly.csv")
    print(R.round(4).to_string(), "\n", D.round(5).to_string())


def final():
    A = rates(24, final=True)
    parts = S.read("final")
    out = [one_quarter(d, A, [f"6m|{s}" for s in range(3)], 24, 6) for d in parts]
    e, meta, P = (np.concatenate([o[0] for o in out]), *(pd.concat([o[k] for o in out], ignore_index=True) for k in (1, 2)))
    for s in range(3):
        P[f"All|{s}", "own"] = np.concatenate([S.sig(d.loc[d["part"] == "test", f"All|{s}"].to_numpy(float)) for d in parts])
    R, D, sq = compare(e, meta, P, [(("6m", "anchored"), ("6m", "own")), (("6m", "anchored"), ("6m", "weekly")), (("6m", "anchored, weekly"), ("6m", "weekly")), (("6m", "anchored"), ("All", "own"))])
    R.to_csv("results/anchor_final.csv", index=False)
    D.to_csv("results/anchor_final_differences.csv", index=False)
    pd.DataFrame({"quarter": meta["quarter"], "event_rate": e, **{" ".join(k): v for k, v in sq.items()}}).groupby("quarter").mean().to_csv("results/anchor_final_quarters.csv")
    print(R.round(5).to_string(), "\n", D.round(6).to_string())


def summary():
    F = {"Winter 2025-26, 24 h": "anchor_winter_h24", "Winter 2025-26, 72 h": "anchor_winter_h72", "Final test 2025-26, 24 h": "anchor_final"}
    T = pd.concat([pd.read_csv(f"results/{f}_differences.csv").iloc[[0]].assign(test=n) for n, f in F.items()], ignore_index=True)
    T["p_holm"] = S.holm(T["p"])
    T["confirmed"] = (T["high95"] < 0) & (T["p_holm"] < .05)
    T.to_csv("results/anchor_tests.csv", index=False)
    print(T.round(5).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("dev", "windows", "winter", "final", "summary"), required=True)
    ap.add_argument("--horizon", type=int, default=24)
    a = ap.parse_args()
    {"dev": lambda: dev(a.horizon), "windows": windows, "winter": lambda: winter(a.horizon), "final": final, "summary": summary}[a.part]()
