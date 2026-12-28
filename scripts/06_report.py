"""Turn saved predictions into the tables and figures used in the README and paper."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from aqi.config import BUCKETS, HORIZONS, LOCKDOWN, TRAIN_END
from aqi.features import bucketize
from aqi.metrics import block_bootstrap_diff, interval_scores, scores

R, F = Path("results"), Path("results/figures")
BLUE, ORANGE, AQUA, GREY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#a3a3a3", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.grid": True,
                     "grid.color": "#ececec", "axes.axisbelow": True, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
MODELS = ["LightGBM", "Wide & Deep", "Equal average", "Global weight", "Regime gate"]


def save(name):
    plt.tight_layout()
    plt.savefig(F / name)
    plt.close()


def point_tables(P):
    d = pd.concat([pd.read_csv(R / f"point_h{h}.csv") for h in HORIZONS] + [pd.read_csv(R / "gru.csv")])
    g = d.groupby(["horizon", "model"])
    t = g[["MAE", "RMSE", "R2"]].mean().join(g["MAE"].std().rename("MAE_sd"))
    base = t.xs("Persistence", level="model")["MAE"]
    t["skill_vs_persistence"] = 1 - t["MAE"] / base.reindex(t.index.get_level_values(0)).to_numpy()
    t.to_csv(R / "summary_point.csv")
    rows = []
    pairs = [("Equal average", "Persistence"), ("Equal average", "LightGBM"), ("Equal average", "Wide & Deep"),
             ("Regime gate", "Equal average"), ("Global weight", "Equal average")]
    for h, p in P.items():
        for a, b in pairs:
            m, lo, hi = block_bootstrap_diff(p.y.to_numpy(float), p[a], p[b], p.Datetime.to_numpy())
            rows.append({"horizon": h, "A": a, "B": b, "MAE_A_minus_B": m, "ci_low": lo, "ci_high": hi,
                         "verdict": "A better" if hi < 0 else "B better" if lo > 0 else "no clear difference"})
    pd.DataFrame(rows).to_csv(R / "significance.csv", index=False)
    return t


def slices(P, seen):
    rows, warn = [], []
    for h, p in P.items():
        target = p.Datetime + pd.Timedelta(hours=h)
        cuts = {"Seen stations": p.StationId.isin(seen), "Unseen stations": ~p.StationId.isin(seen),
                "Before lockdown": target < LOCKDOWN, "Lockdown onward": target >= LOCKDOWN}
        for k, m in cuts.items():
            for model in ("Persistence", "LightGBM", "Wide & Deep", "Equal average"):
                rows.append({"horizon": h, "slice": k, "model": model, "n": int(m.sum()),
                             "stations": p.StationId[m].nunique(), **scores(p.y[m], p[model][m])})
        # early warning: air is not yet Very Poor; will it be at t+h?
        q = p[p.aqi <= 300]
        hit = q.y > 300
        for model in ("Persistence", "Climatology", "LightGBM", "Wide & Deep", "Equal average"):
            a = q[model] > 300
            warn.append({"horizon": h, "model": model, "base_rate": hit.mean(),
                         "AUPRC": average_precision_score(hit, q[model]),
                         "recall_at_300": (a & hit).sum() / hit.sum(),
                         "precision_at_300": (a & hit).sum() / max(1, a.sum()) if a.any() else np.nan})
    pd.DataFrame(rows).to_csv(R / "slices.csv", index=False)
    pd.DataFrame(warn).to_csv(R / "early_warning.csv", index=False)


def interval_tables(I):
    pd.concat([pd.read_csv(R / f"interval_h{h}.csv") for h in HORIZONS]).to_csv(R / "summary_interval.csv", index=False)
    rows = []
    for h, p in I.items():
        names = [c[3:] for c in p if c.startswith("lo|")]
        by = {"category": np.array(BUCKETS)[bucketize(p.aqi)], "month": p.Datetime.dt.strftime("%Y-%m").to_numpy()}
        for kind, key in by.items():
            for v in np.unique(key):
                m = key == v
                for k in names:
                    rows.append({"horizon": h, "by": kind, "value": v, "method": k, "n": int(m.sum()),
                                 **interval_scores(p.y[m], p[f"lo|{k}"][m], p[f"hi|{k}"][m], .1)})
    t = pd.DataFrame(rows)
    t.to_csv(R / "interval_slices.csv", index=False)
    worst = (t.assign(gap=(t.coverage - .9).abs()).groupby(["horizon", "by", "method"]).gap.agg(["mean", "max"]))
    worst.to_csv(R / "interval_gap.csv")
    return t


def fig_leakage():
    d = pd.read_csv(R / "leakage_audit.csv")
    look = d[d.model.str.startswith("Bucket")].R2.iloc[0]
    d = d[d.model == "Hybrid"].set_index(["bucket_input", "split"]).R2
    lab = ["Original setup\n(category as input)", "Category removed", "Category removed,\nlater dates",
           "Category removed,\nnew stations"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    v = np.array([d[(True, "random")], d[(False, "random")], d[(False, "chronological")], d[(False, "station")]])
    ax.barh(lab[::-1], v[::-1], color=[BLUE] * 3 + [ORANGE], height=.55)
    for i, x in enumerate(v[::-1]):
        ax.text(x - .02, i, f"{x:.2f}", va="center", ha="right", color="white", fontweight="bold")
    ax.axvline(look, color=INK, lw=1, ls="--")
    ax.text(look - .01, -.62, f"category lookup table: {look:.2f}", ha="right", va="center", fontsize=7)
    ax.set(xlim=(0, 1.05), xlabel="R² of the original hybrid model", ylim=(-.85, 3.5))
    ax.grid(axis="y", visible=False)
    save("leakage_audit.png")


def fig_skill(t):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    s = t["skill_vs_persistence"].unstack("model") * 100
    style = {"Equal average": BLUE, "LightGBM": ORANGE, "GRU (24 h window)": GREY}
    w = .26
    for j, (m, c) in enumerate(style.items()):
        x = np.arange(4) + (j - 1) * (w + .02)
        ax.bar(x, s[m], w, color=c, label={"Equal average": "Hybrid (equal average)"}.get(m, m))
        for a, b in zip(x, s[m]):
            ax.text(a, b + .5, f"{b:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(4), [f"{h} h ahead" for h in HORIZONS])
    ax.set_ylabel("MAE reduction vs persistence (%)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, s[list(style)].max().max() * 1.22)
    ax.legend(loc="upper right", fontsize=7)
    save("skill_by_horizon.png")


def fig_coverage(t, h=24):
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 4), sharey=True)
    d = t[(t.horizon == h)]
    names = {"Static, pooled": ORANGE, "Adaptive, regime": BLUE}
    for a, kind, order in ((ax[0], "category", BUCKETS), (ax[1], "month", sorted(d[(d.by == "month")].value.unique())[:12])):
        for k, c in names.items():
            v = d[(d.by == kind) & (d.method == k)].set_index("value").coverage.reindex(order) * 100
            a.plot(range(len(order)), v, "o-", color=c, lw=1.5, ms=4.5, mec="white", mew=.8, label={"Static, pooled": "One fixed margin", "Adaptive, regime": "Adaptive, per category"}[k])
        a.axhline(90, color=INK, lw=1, ls="--")
        a.set_xticks(range(len(order)), [o.replace("Satisfactory", "Satisf.") if kind == "category" else pd.Timestamp(o).strftime("%b\n%y") for o in order], fontsize=7)
    ax[0].set(title="By AQI category at forecast time", ylabel="Coverage (%), target 90")
    ax[1].set(title="By month of the test year", ylabel="Coverage (%), target 90")
    ax[0].legend(loc="lower left")
    save("interval_coverage.png")


def fig_example(P, I, h=24):
    p = P[h].merge(I[h][["StationId", "Datetime", "lo|Adaptive, regime", "hi|Adaptive, regime"]], on=["StationId", "Datetime"])
    s = "DL019" if (p.StationId == "DL019").any() else p.StationId.iloc[0]
    q = p[p.StationId == s].assign(t=lambda x: x.Datetime + pd.Timedelta(hours=h)).set_index("t")
    q = q["2019-10-15":"2019-12-05"].asfreq("h")
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.fill_between(q.index, q["lo|Adaptive, regime"], q["hi|Adaptive, regime"], color=BLUE, alpha=.18, lw=0, label="90 % interval")
    ax.plot(q.index, q["Equal average"], color=BLUE, lw=1.2, label="Hybrid forecast made 24 h earlier")
    ax.plot(q.index, q.y, color=INK, lw=.9, label="Observed AQI")
    ax.set(ylabel="AQI", title=f"Station {s}, autumn 2019 pollution episode")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=7)
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=14))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    save("episode_example.png")


def fig_importance():
    s = pd.concat({h: pd.read_csv(R / f"shap_h{h}.csv", index_col=0).iloc[:, 0] for h in (1, 24, 72)}, axis=1)
    s = s / s.sum() * 100
    fig, ax = plt.subplots(3, 1, figsize=(3.5, 4.6), sharex=True)
    for a, h in zip(ax, s):
        v = s[h].nlargest(6)[::-1]
        a.barh(v.index, v, color=BLUE, height=.6)
        a.set(title=f"{h} h ahead")
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", labelsize=7)
    ax[-1].set_xlabel("Share of |SHAP| (%)")
    save("shap_importance.png")


if __name__ == "__main__":
    P = {h: pd.read_parquet(f"data/pred_h{h}.parquet") for h in HORIZONS}
    I = {h: pd.read_parquet(f"data/interval_h{h}.parquet") for h in HORIZONS}
    f = pd.read_parquet("data/features.parquet", columns=["StationId", "Datetime"])
    seen = f[f.Datetime < TRAIN_END].StationId.unique()
    t = point_tables(P)
    slices(P, seen)
    c = interval_tables(I)
    fig_leakage(); fig_skill(t); fig_coverage(c); fig_example(P, I); fig_importance()
    print(t.round(3).to_string())
