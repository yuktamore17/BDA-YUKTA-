"""Figures of the season-anchored correction, and a calendar of the risk that each training window misses."""
import importlib

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

A = importlib.import_module("44_article_figures")
plt, save, BLUE, ORANGE, AQUA, INK, MUTED = A.plt, A.save, A.BLUE, A.ORANGE, A.AQUA, A.INK, A.MUTED
csv = lambda n: pd.read_csv(f"results/{n}.csv")
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f7fc", "#9ec5f4", "#2a78d6", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#b3401a", ORANGE, "#f0efec", BLUE, "#184f95"])


def anchor():
    f, ax = plt.subplots(2, 2, figsize=(7.4, 5.4))
    a = ax[0, 0]
    W = csv("anchor_windows")
    g = W.groupby("months").apply(lambda x: pd.Series({k: np.average(x[k], weights=x["hours"]) for k in ("own", "anchored")}), include_groups=False)
    x = np.arange(len(g))
    a.vlines(x, g["anchored"], g["own"], color="#c3c2b7", lw=3)
    a.plot(x, g["own"], "o", color=ORANGE, ms=7, label="uncorrected")
    a.plot(x, g["anchored"], "o", color=BLUE, ms=7, label="season-anchored")
    a.set_xticks(x, g.index)
    a.set(xlabel="Months of training data", ylabel="Brier score", ylim=(0, .055), title="(a) Helps only where a season is missing")
    a.legend(loc="lower left")
    a = ax[0, 1]
    for h, c, y in ((6, AQUA, 14), (24, BLUE, 3), (72, ORANGE, -9)):
        q = csv(f"anchor_dev_quarters_h{h}")
        s = [0, *[float(k[2:]) for k in q if k.startswith("s=")]]
        v = np.array([np.average(q[k], weights=q["hours"]) for k in ["own", *[k for k in q if k.startswith("s=")]]])
        v = 100 * (v / v[0] - 1)
        a.plot(s, v, "-", color=c, lw=2, label=f"{h} h ahead")
        k = {6: .2, 24: .3, 72: .6}[h]
        a.plot(k, v[s.index(k)], "o", color=c, ms=7, mec="white")
    a.axhline(0, color=INK, lw=.8)
    a.set(xlabel="Strength s (dots: fixed before the tests)", ylabel="Change in Brier score (%)", ylim=(-22, 42), title="(b) A partial shift beats the full one")
    a.legend(loc="upper left")
    a = ax[1, 0]
    w = pd.read_csv("results/anchor_winter_weekly.csv", parse_dates=["week"])
    a.fill_between(w["week"], 100 * w["observed"], color="#c8c7bf", lw=0, label="observed")
    a.plot(w["week"], 100 * w["own"], color=ORANGE, lw=2, label="uncorrected")
    a.plot(w["week"], 100 * w["anchored"], color=BLUE, lw=2, label="season-anchored")
    a.xaxis.set_major_formatter(A.plt.matplotlib.dates.DateFormatter("%b"))
    a.set(ylabel="% of station-hours above 300", ylim=(0, 52), title="(c) Winter 2025–26, 24 h ahead")
    a.legend(loc="upper right")
    a = ax[1, 1]
    T = csv("anchor_tests").iloc[::-1].reset_index(drop=True)
    k = 100 * T["relative"] / T["diff"]
    y = np.arange(len(T))
    a.axvline(0, color=INK, lw=.8)
    for i, r in T.iterrows():
        c = BLUE if r["confirmed"] else MUTED
        a.plot([r["low95"] * k[i], r["high95"] * k[i]], [i, i], color=c, lw=2)
        a.plot(r["diff"] * k[i], i, "o", color=c, ms=8, mfc=c if r["confirmed"] else "white")
        a.annotate(f"{r['diff'] * k[i]:+.0f}%".replace("-", "−"), (r["diff"] * k[i], i), (0, 8), textcoords="offset points", ha="center", color=INK)
    a.set_yticks(y, [t.replace(", ", "\n").replace("2025-26", "2025–26") for t in T["test"]])
    a.set(xlabel="Change in Brier score (%), 95% interval", ylim=(-.5, 2.6), title="(d) Planned tests")
    a.grid(axis="y", visible=False)
    save(f, "article_anchor")


def calendar():
    d = pd.read_csv("results/pub_main_weekly.csv", parse_dates=["week"])
    mid = d["week"] + pd.Timedelta(days=3)
    d, mid = d[mid.dt.year < 2025].copy(), mid[mid.dt.year < 2025]
    d["y"], d["w"] = mid.dt.year, np.minimum((mid.dt.day_of_year - 1) // 7, 51)
    f, ax = plt.subplots(3, 1, figsize=(7.4, 5.2), sharex=True)
    panels = [(100 * d["observed"], SEQ, 0, 40, "(a) Observed share of station-hours above 300", "%"),
              (100 * (d["6m own"] - d["observed"]), DIV, -30, 30, "(b) Stated minus observed, trained on the latest six months", "points"),
              (100 * (d["All own"] - d["observed"]), DIV, -30, 30, "(c) Stated minus observed, trained on all years", "points")]
    for a, (v, cmap, lo, hi, title, unit) in zip(ax, panels):
        t = d.assign(v=v).pivot_table(index="y", columns="w", values="v").reindex(columns=range(52))
        m = a.pcolormesh(np.arange(53), np.arange(len(t) + 1), np.ma.masked_invalid(t.to_numpy()), cmap=cmap, vmin=lo, vmax=hi, edgecolor="white", lw=.6)
        a.set_yticks(np.arange(len(t)) + .5, t.index)
        a.invert_yaxis()
        a.grid(False)
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_title(title)
        b = f.colorbar(m, ax=a, pad=.015, extend="max" if lo == 0 else "both")
        b.outline.set_visible(False)
        b.set_label(unit)
    ax[-1].set_xticks([(pd.Timestamp(2023, k, 1).day_of_year - 1) / 7 for k in range(1, 13)], list("JFMAMJJASOND"), ha="left")
    save(f, "article_calendar")
    print(panels[1][0].abs().max(), panels[2][0].abs().max(), panels[0][0].max())


if __name__ == "__main__":
    anchor()
    calendar()
