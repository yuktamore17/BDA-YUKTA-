"""Agreement of the computed AQI with the published one, gas units, and the role of gases in high-pollution hours."""
import json

import numpy as np
import pandas as pd

from aqi.features import bucketize
from aqi.index import BREAKS, LEVELS, cpcb_aqi
from aqi.recent import GASES

CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]


def published():
    d = pd.read_csv("data/station_hour.csv", parse_dates=["Datetime"], usecols=["StationId", "Datetime", "AQI", *GASES])
    c = pd.concat([pd.DataFrame({"pub": g["AQI"], "calc": cpcb_aqi(g[GASES])}).dropna()
                   for g in (x.set_index("Datetime").asfreq("h") for _, x in d.groupby("StationId"))])
    out = {}
    for name, pub in (("capped at 500", c["pub"].clip(upper=500)), ("as published", c["pub"])):
        e = c["calc"] - pub
        out[name] = {"hours": len(c), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "bias": e.mean(), "limits_low": e.mean() - 1.96 * e.std(), "limits_high": e.mean() + 1.96 * e.std(),
                     "within_10": (e.abs() <= 10).mean()}
    a, b = bucketize(c["pub"].to_numpy()), bucketize(c["calc"].to_numpy())
    M = pd.crosstab(pd.Categorical.from_codes(a, CATS), pd.Categorical.from_codes(b, CATS), dropna=False)
    M.to_csv("results/aqi_agreement_matrix.csv")
    po, pe = (a == b).mean(), sum((a == k).mean() * (b == k).mean() for k in range(6))
    out["category"] = {"agree": po, "kappa": (po - pe) / (1 - pe), "within_one": (np.abs(a - b) <= 1).mean()}
    for lim in (300, 400):
        p, q = c["pub"] > lim, c["calc"] > lim
        out[f"above {lim}"] = {"published": int(p.sum()), "computed": int(q.sum()), "both": int((p & q).sum()), "sensitivity": (p & q).sum() / p.sum(), "precision": (p & q).sum() / q.sum()}
    return out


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
    r = {"published": published(), "units": units(), "effect": effect()}
    json.dump(r, open("results/aqi_checks.json", "w"), indent=1, default=float)
    print(json.dumps(r, indent=1, default=lambda v: round(float(v), 4)))
    print(pd.read_csv("results/aqi_agreement_matrix.csv").to_string())
