"""Agreement of the computed AQI with the published one, gas units, and the role of gases in high-pollution hours."""
import importlib
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aqi.features import bucketize
from aqi.index import BREAKS, LEVELS, cpcb_aqi
from aqi.recent import GASES

CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def compare(c, matrix=None):
    """Agreement of computed (calc) with published (pub) values. The formula stops at 500, so published values are capped first."""
    out = {}
    for name, pub in (("capped at 500", c["pub"].clip(upper=500)), ("as published", c["pub"])):
        e = c["calc"] - pub
        out[name] = {"hours": len(c), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "median": e.abs().median(), "bias": e.mean(), "limits_low": e.mean() - 1.96 * e.std(), "limits_high": e.mean() + 1.96 * e.std(),
                     "within_10": (e.abs() <= 10).mean(), "correlation": np.corrcoef(c["calc"], pub)[0, 1]}
    a, b = bucketize(c["pub"].to_numpy()), bucketize(c["calc"].to_numpy())
    if matrix:
        pd.crosstab(pd.Categorical.from_codes(a, CATS), pd.Categorical.from_codes(b, CATS), dropna=False).to_csv(matrix)
    po, pe = (a == b).mean(), sum((a == k).mean() * (b == k).mean() for k in range(6))
    out["category"] = {"agree": po, "kappa": (po - pe) / (1 - pe), "within_one": (np.abs(a - b) <= 1).mean()}
    for lim in (300, 400):
        p, q = c["pub"] > lim, c["calc"] > lim
        out[f"above {lim}"] = {"published": int(p.sum()), "computed": int(q.sum()), "both": int((p & q).sum()), "sensitivity": (p & q).sum() / p.sum(), "precision": (p & q).sum() / q.sum()}
    return out


def kaggle():
    d = pd.read_csv("data/station_hour.csv", parse_dates=["Datetime"], usecols=["StationId", "Datetime", "AQI", *GASES])
    return pd.concat([pd.DataFrame({"pub": g["AQI"], "calc": cpcb_aqi(g[GASES])}).dropna()
                      for g in (x.set_index("Datetime").asfreq("h") for _, x in d.groupby("StationId"))])


def names():
    """OpenAQ station id for each CPCB archive id, matched by station name."""
    norm = lambda s: re.sub(r"\W", "", s.lower())
    ours = {norm(v["name"]): k for k, v in json.load(open("data/recent_stations.json")).items()}
    a = pd.read_parquet("data/cpcb/aqi_wide.parquet", columns=["Station ID", "Station Name"]).drop_duplicates()
    k = a["Station Name"].map(norm).map(ours)
    return dict(zip(a["Station ID"][k.notna()], k.dropna()))


def recent():
    """AQI computed from OpenAQ readings against the value CPCB published for the same station and hour, 2025-2026."""
    pub = importlib.import_module("30_fetch_cpcb").published(list(names()))
    c = pd.read_parquet("data/era_recent_all.parquet").dropna().astype({"StationId": str})
    return c.merge(pub.assign(StationId=pub["StationId"].map(names())), on=["StationId", "Datetime"]).rename(columns={"aqi": "calc"})


def definitions(step=30):
    """Two readings of the CPCB rule against the published hourly AQI, both from CPCB's own concentrations, 2025-2026."""
    M = importlib.import_module("30_fetch_cpcb")
    L, out = sorted(names()), {"concentration": [], "index": []}
    for k in range(0, len(L), step):
        a = pd.read_parquet("data/cpcb/hourly.parquet", columns=["Station ID", "Timestamp", *M.COLS], filters=[("Station ID", "in", L[k:k + step]), ("Timestamp", ">=", pd.Timestamp("2025-02-01", tz="UTC"))]).rename(columns=M.COLS)
        a["Datetime"] = pd.DatetimeIndex(a["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
        pub = M.published(L[k:k + step]).set_index(["StationId", "Datetime"])["pub"]
        for s, g in a.groupby("Station ID"):
            g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].asfreq("h")
            if s in pub.index.get_level_values(0):
                for how in out:
                    out[how].append(pd.DataFrame({"calc": cpcb_aqi(g, how), "pub": pub[s].reindex(g.index)}).dropna())
    return {k: compare(pd.concat(v)) for k, v in out.items()}


def by_year(every=20):
    """The same comparison for each year 2018-2024, at every 20th station of the holdout."""
    M = importlib.import_module("30_fetch_cpcb")
    ids = sorted(pd.read_parquet("data/holdout.parquet", columns=["StationId"])["StationId"].unique())[::every]
    a = pd.read_parquet("data/cpcb/hourly.parquet", columns=["Station ID", "Timestamp", *M.COLS], filters=[("Station ID", "in", ids), ("Timestamp", ">=", pd.Timestamp("2018-01-01", tz="UTC")), ("Timestamp", "<", pd.Timestamp("2024-12-31 22:00", tz="UTC"))]).rename(columns=M.COLS)
    a["Datetime"] = pd.DatetimeIndex(a["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
    pub, parts = M.published(ids), []
    for s, g in a.groupby("Station ID"):
        g = g.drop_duplicates("Datetime").set_index("Datetime").sort_index()[GASES].asfreq("h")
        p = pub[pub["StationId"] == s].set_index("Datetime")["pub"].reindex(g.index).clip(upper=500)
        parts.append(pd.DataFrame({"written": cpcb_aqi(g), "index": cpcb_aqi(g, "index"), "pub": p}).dropna())
    d = pd.concat(parts)
    e = d[["written", "index"]].sub(d["pub"], axis=0).abs()
    T = pd.concat([e.groupby(e.index.year).mean().add_prefix("MAE "), (d > 300).groupby(d.index.year).sum().add_prefix("above 300 ")], axis=1)
    T.insert(0, "hours", d.groupby(d.index.year).size())
    T.to_csv("results/aqi_definition_by_year.csv", index_label="year")
    return T


def unit_table(step=40):
    """OpenAQ values, as stored, divided by CPCB's own values, whose units are part of its archive."""
    M = importlib.import_module("30_fetch_cpcb")
    ids, unit = names(), {v: k.split("(")[1].rstrip(")") for k, v in M.COLS.items()}
    back = {"PM2.5": "pm25", "PM10": "pm10", "NO": "no", "NO2": "no2", "SO2": "so2", "O3": "o3", "CO": "co"}
    parts, L = [], sorted(ids)
    for k in range(0, len(L), step):
        a = pd.read_parquet("data/cpcb/hourly.parquet", columns=["Station ID", "Timestamp", *M.COLS], filters=[("Station ID", "in", L[k:k + step]), ("Timestamp", ">=", pd.Timestamp("2025-02-19", tz="UTC"))]).rename(columns=M.COLS)
        a["Datetime"] = pd.DatetimeIndex(a["Timestamp"]).tz_localize(None) + pd.Timedelta(hours=1)
        a["location_id"] = a["Station ID"].map(ids).astype(int)
        r = pd.read_parquet("data/recent_hourly.parquet", filters=[("location_id", "in", a["location_id"].unique().tolist()), ("parameter", "in", list(back.values()))])
        for v, name in back.items():
            j = r[r["parameter"] == name].merge(a[["location_id", "Datetime", v]], on=["location_id", "Datetime"])
            j = j[(j[v] > (.1 if v == "CO" else 2)) & (j["value"] > 0)]
            parts.append(pd.DataFrame({"pollutant": v, "label": j["units"].astype(str), "id": j["location_id"], "ratio": (j["value"] / j[v]).astype("float32")}))
    d = pd.concat(parts, ignore_index=True)
    st = d.groupby(["pollutant", "label", "id"])["ratio"].median()
    g = d.groupby(["pollutant", "label"])["ratio"]
    T = pd.DataFrame({"hours": g.size(), "stations": st.groupby(level=[0, 1]).size(), "median ratio": g.median(), "station p5": st.groupby(level=[0, 1]).quantile(.05), "station p95": st.groupby(level=[0, 1]).quantile(.95)}).reset_index()
    T.insert(1, "CPCB unit", T["pollutant"].map(unit))
    T.to_csv("results/unit_table.csv", index=False)
    return T


def bland_altman(sets):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.3), sharex=True)
    for a, (title, c) in zip(ax, sets):
        pub = c["pub"].clip(upper=500)
        e, m = c["calc"] - pub, (c["calc"] + pub) / 2
        h = a.hexbin(m, e, gridsize=(60, 40), extent=(0, 500, -150, 150), bins="log", cmap="Blues", mincnt=1, lw=0, rasterized=True)
        for v, ls in ((e.mean(), "-"), (e.mean() - 1.96 * e.std(), "--"), (e.mean() + 1.96 * e.std(), "--")):
            a.axhline(v, color="#f47230", lw=1.1, ls=ls)
            a.annotate(f"{v:+.0f}".replace("-", "−"), (500, v), xytext=(2, 0), textcoords="offset points", va="center", fontsize=7, color="#191919")
        a.set(title=title, ylabel="Computed − reference", ylim=(-150, 150), xlim=(0, 500))
        fig.colorbar(h, ax=a, pad=.1, aspect=18).set_label("Hours")
    ax[1].set_xlabel("Mean of computed and reference AQI")
    plt.tight_layout()
    plt.savefig("results/figures/bland_altman.png")


def units():
    """NOx in ppb equals NO + NO2 in ppb. Where NO and NO2 are ug/m3 it equals NO / 1.23 + NO2 / 1.88 instead.
    Before December 2026 the archive stored NOx 1,000 times too small."""
    r = pd.read_parquet("data/recent_hourly.parquet", filters=[("parameter", "in", ["no", "no2", "nox"])])
    K = ["location_id", "Datetime"]
    no, no2, nox = (r[r["parameter"] == k][[*K, "units", "value"]].rename(columns={"value": k}) for k in ("no", "no2", "nox"))
    w = no2.merge(no.drop(columns="units"), on=K).merge(nox.drop(columns="units"), on=K)
    w = w[(w["no"] > 1) & (w["no2"] > 1) & (w["nox"] > 0)]
    w["label"] = np.where(w["units"] == "ppb", "labelled ppb", "labelled ug/m3")
    w.loc[w["label"] == "labelled ppb", "nox"] *= 1000
    w["mass"] = np.log((w["no"] / 1.23 + w["no2"] / 1.88) / w["nox"]).abs()
    w["sum"] = np.log((w["no"] + w["no2"]) / w["nox"]).abs()
    s = w.groupby(["location_id", "label"])[["mass", "sum"]].median().unstack()
    fit = pd.DataFrame({k: np.select([(s["mass", k] < .05) & (s["mass", k] < s["sum", k]), s["sum", k] < .05], ["mass", "sum"], "unclear") for k in ("labelled ppb", "labelled ug/m3")}, index=s.index)
    fit[s["mass"].isna().to_numpy()] = "no data"
    fit.to_csv("results/unit_check_stations.csv")
    return {"hours": len(w), "stations": len(fit), "before": fit["labelled ppb"].value_counts().to_dict(), "after": fit["labelled ug/m3"].value_counts().to_dict(),
            "same before and after": int(((fit.iloc[:, 0] == fit.iloc[:, 1]) & fit.iloc[:, 0].isin(["mass", "sum"])).sum())}


def effect():
    """Recompute the AQI of July to December 2026 as if NO2 and SO2 were ppb at every station that is not confirmed as ug/m3."""
    fit = pd.read_csv("results/unit_check_stations.csv", index_col=0)
    ok = fit.index[(fit["labelled ppb"] == "mass") & (fit["labelled ug/m3"] != "sum")]
    f = pd.read_parquet("data/era_recent.parquet", columns=["StationId", "Datetime", *GASES, "aqi", "PM2.5_mean24", "PM10_mean24"], filters=[("Datetime", ">=", pd.Timestamp("2026-07-01"))])
    pm = np.fmax(*(np.interp(f[f"{p}_mean24"], BREAKS[p], LEVELS) for p in ("PM2.5", "PM10")))
    a, b = [], []
    for s, g in f.groupby("StationId"):
        if int(s) in ok:
            continue
        g = g.set_index("Datetime").asfreq("h")[GASES]
        a.append(cpcb_aqi(g))
        b.append(cpcb_aqi(g.assign(NO2=g["NO2"] * 1.88, SO2=g["SO2"] * 2.62)))
    a, b = pd.concat(a), pd.concat(b)
    k = a.notna() & b.notna()
    a, b = a[k], b[k]
    out = {"confirmed stations": len(ok), "other stations": int((~f.drop_duplicates("StationId")["StationId"].astype(int).isin(ok)).sum()), "mean change in AQI": (b - a).mean(), "share changed": ((b - a) > .5).mean(),
           "above 300 as is": int((a > 300).sum()), "above 300 if ppb": int((b > 300).sum())}
    for lim in (300, 400):
        out[f"above {lim}: set by particles"] = (pm > lim - 5)[f["aqi"] > lim].mean()
    return out


if __name__ == "__main__":
    old, new = kaggle(), recent()
    bland_altman((("(a) 2015–2020, against the Kaggle file", old), ("(b) 2025–2026, against CPCB", new)))
    y = new["Datetime"].dt.month.isin([10, 11, 12, 1, 2])
    r = {"published": compare(old, "results/aqi_agreement_matrix.csv"), "recent": compare(new, "results/aqi_agreement_matrix_recent.csv"), "recent, October to February": compare(new[y]), "definitions": definitions(), "units": units(), "effect": effect()}
    r["recent"]["stations"] = int(new["StationId"].nunique())
    print(by_year().round(2).to_string())
    print(unit_table().round(3).to_string())
    json.dump(r, open("results/aqi_checks.json", "w"), indent=1, default=float)
    print(json.dumps(r, indent=1, default=lambda v: round(float(v), 4)))
    print(pd.read_csv("results/aqi_agreement_matrix.csv").to_string())
