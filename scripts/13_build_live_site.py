"""Write the 2025-2026 files the website reads: map history, latest forecasts, game rounds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from aqi.config import HORIZONS

OUT = Path("docs/data")
MODEL, LO, HI = "Hybrid (full)", "lo|Retrained, adaptive", "hi|Retrained, adaptive"


def ints(s):
    return [None if pd.isna(v) else int(round(v)) for v in s]


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))
    print(name, f"{(OUT / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    meta = json.loads(Path("data/recent_stations.json").read_text())
    r = pd.read_parquet("data/era_recent_all.parquet")
    P = {h: pd.read_parquet(f"data/recent_pred_h{h}.parquet") for h in HORIZONS}
    A = r.pivot(index="Datetime", columns="StationId", values="aqi").asfreq("h")
    ids = list(A.columns)
    day = A.resample("D").mean().where(A.resample("D").count() >= 12)
    day = day[day.notna().sum(axis=1) >= 20]
    day = day.asfreq("D")
    short = lambda i: meta[i]["name"].rsplit(" - ", 1)[0]
    dump("map.json", {"start": str(day.index[0].date()), "stations": [
        {"id": i, "name": short(i), "agency": meta[i]["name"].rsplit(" - ", 1)[1], "lat": meta[i]["lat"], "lon": meta[i]["lon"],
         "d": ints(day[i])} for i in ids]})

    live = {}
    for h, p in P.items():
        for x in p[p["live"]].itertuples(index=False):
            row = dict(zip(p.columns, x))
            s = live.setdefault(row["StationId"], {"t": row["Datetime"].strftime("%Y-%m-%dT%H:00"), "aqi": int(round(row["aqi"])), "f": {}})
            s["f"][h] = [min(500, int(round(row[c]))) for c in (MODEL, LO, HI)]          # the AQI stops at 500
    for i, s in live.items():
        end = pd.Timestamp(s["t"])
        s["past"] = ints(A[i].reindex(pd.date_range(end - pd.Timedelta(days=7), end, freq="h")))
    dump("live.json", live)

    # game rounds: a seeded random draw of test cases with complete history, not a selection of good ones
    g = P[24][~P[24]["live"]].dropna(subset=["y"]).sample(1500, random_state=7)
    rounds, used = [], set()
    for x in g.to_dict("records"):
        past = A[x["StationId"]].reindex(pd.date_range(x["Datetime"] - pd.Timedelta(hours=72), x["Datetime"], freq="3h"))
        if past.notna().all() and x["StationId"] not in used and len(rounds) < 60:
            used.add(x["StationId"])
            rounds.append({"s": short(x["StationId"]), "t": x["Datetime"].strftime("%Y-%m-%dT%H:00"), "past": ints(past),
                           "y": int(round(x["y"])), **{k: min(500, int(round(x[c]))) for k, c in (("m", MODEL), ("lo", LO), ("hi", HI))}})
    dump("game.json", rounds)
    pt = pd.concat([pd.read_csv(f"results/recent_point_h{h}.csv") for h in HORIZONS])
    iv = pd.concat([pd.read_csv(f"results/recent_interval_h{h}.csv") for h in HORIZONS])
    dump("recent.json", {"models": pt[["horizon", "model", "MAE", "R2"]].round(3).to_dict("records"),
                         "intervals": iv[["horizon", "model", "margin", "coverage", "winkler"]].round(3).to_dict("records")})

    # figure for the paper: skill of old and new models on July-December 2026
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.size"] = 8
    q = pt.pivot(index="horizon", columns="model", values="MAE")
    skill = 100 * (1 - q.div(q["Persistence"], axis=0))
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    names = {"Frozen 2015-18": "Trained on 2015–2018 only", "Retrained 2025-26": "Trained on 2025–2026", "Hybrid (full)": "2025–2026 hybrid, all inputs"}
    for k, ((m, label), c) in enumerate(zip(names.items(), ("#8c8c8c", "#2a78d6", "#8a1c3a"))):
        b = ax.bar(np.arange(4) + (k - 1) * .27, skill[m], .25, label=label, color=c)
        ax.bar_label(b, fmt="%.0f%%", fontsize=6.5, padding=2)
    ax.set_xticks(range(4), [f"{h} h" for h in skill.index])
    ax.set(ylabel="MAE reduction vs persistence (%)", ylim=(0, skill[list(names)].max().max() * 1.35))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig("results/figures/then_and_now.png", dpi=400)

# the winter risk test (scripts 23 and 26)
_w, _r = pd.read_csv("results/winter_weekly.csv"), pd.read_csv("results/winter_h24.csv").set_index(["limit", "model", "map"])["brier"]
_pct = lambda c: [round(100 * v, 1) for v in _w[c]]
json.dump({"week": _w["week"].str[:10].tolist(), "observed": _pct("observed"), "models": [
    {"name": "Trained Feb–Jul 2025", "note": "It ranked hours well but had seen only a few winter days, so its chances were far too low.", "risk": _pct("Risk model 2025, own"), "brier": _r[300, "+ weather forecasts", "own probability"]},
    {"name": "Hybrid, corrected weekly", "note": "Its chances were corrected every week with results that had already arrived.", "risk": _pct("Hybrid, weekly map"), "brier": _r[300, "Current hybrid forecast", "rolling map"]},
    {"name": "Feb–Jul 2025, season-corrected", "note": "The Feb–Jul 2025 model again, raised by how often the same weeks were above 300 a year earlier. No retraining.", "risk": [round(100 * v, 1) for v in pd.read_csv("results/anchor_winter_weekly.csv")["anchored"]], "brier": pd.read_csv("results/anchor_winter_h24.csv").set_index(["model", "map"]).loc[("Classifier", "anchored"), "brier"]},
    {"name": "Trained 2015–2018", "note": "Seven years old, but it had seen four winters. It needed no correction.", "risk": _pct("Risk model 2015-18, own"), "brier": _r[300, "Risk model 2015-18", "own probability"]}]},
    open("docs/data/winter.json", "w"), separators=(",", ":"), ensure_ascii=False)
