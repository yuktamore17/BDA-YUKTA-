"""Multi-panel figures of the article, from the tables written by 40_published_score.py."""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S = importlib.import_module("40_published_score")
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 220})


def save(f, name):
    f.tight_layout()
    f.savefig(f"results/figures/{name}.png")
    plt.close(f)


def coverage():
    """Window length, gain by quarter, gain with each year left out."""
    R, D = pd.read_csv("results/pub_windows.csv").set_index(["model", "map"]), pd.read_csv("results/pub_main_robustness.csv")
    f, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), width_ratios=[1.05, 1.3, .9])
    names = ["3m", "6m", "9m", "12m", "24m", "12m, a year older"]
    for m, c, k, lab in (("own", BLUE, -.12, "own probability"), ("weekly", ORANGE, .12, "weekly map")):
        r = R.loc[[(n, m) for n in names]]
        x = np.arange(6) + k
        ax[0].errorbar(x, r["brier"], [r["brier"] - r["brier_low"], r["brier_high"] - r["brier"]], fmt="o", ms=5, color=c, lw=1.4, label=lab)
    ax[0].set_xticks(range(6), ["3", "6", "9", "12", "24", "12,\nolder"])
    ax[0].set(xlabel="Months of training data", ylabel="Brier score", title="(a) Same size, same stations")
    ax[0].set_ylim(0, .1)
    ax[0].legend(loc="upper right", fontsize=7.5)
    q = D[(D["by"] == "quarter") & (D["map"] == "own")]
    x = np.arange(len(q))
    ax[1].axhline(0, color=INK, lw=.8)
    ax[1].errorbar(x, q["diff"], [q["diff"] - q["low95"], q["high95"] - q["diff"]], fmt="o", ms=4.5, color=BLUE, lw=1.2)
    ax[1].set_xticks(x[::2], [s[2:4] + s[4:] for s in q["group"]][::2], rotation=45)
    ax[1].set(title="(b) All years minus latest 6 months", ylabel="Difference in Brier score")
    y = D[(D["by"] == "without year") & (D["map"] == "own")]
    ax[2].axvline(0, color=INK, lw=.8)
    ax[2].errorbar(y["diff"], np.arange(len(y)), xerr=[y["diff"] - y["low95"], y["high95"] - y["diff"]], fmt="o", ms=5, color=BLUE, lw=1.4)
    ax[2].set_yticks(np.arange(len(y)), [f"without {g}" for g in y["group"]])
    ax[2].invert_yaxis()
    ax[2].xaxis.set_major_locator(plt.MaxNLocator(3))
    ax[2].set(title="(c) One year left out", xlabel="Difference")
    save(f, "article_coverage")


def curves(p, e, n=10, least=200):
    """Mean stated probability and observed share in n equal-width bins with at least `least` forecasts."""
    b = np.minimum((p * n).astype(int), n - 1)
    c = np.bincount(b, minlength=n)
    k = c >= least
    return np.bincount(b, p, n)[k] / c[k], np.bincount(b, e, n)[k] / c[k]


def final():
    """Sealed test: stated risk against observed share by week, reliability, precision and recall."""
    P, M = S.probabilities(S.read("final"), ["All|0", "6m|0", "All, computed", "Logistic"])
    e = (M["p"].to_numpy(float) > 300).astype(float)
    f, ax = plt.subplots(1, 3, figsize=(7.4, 2.75), width_ratios=[1.5, 1, 1])
    w = pd.read_csv("results/pub_final_weekly.csv", parse_dates=["week"])
    w = w[w["week"] >= "2024-12-30"]
    ax[0].fill_between(w["week"], 100 * w["observed"], color="#c9c8c2", lw=0, label="observed")
    ax[0].plot(w["week"], 100 * w["All weekly"], color=BLUE, lw=1.6, label="all years")
    ax[0].plot(w["week"], 100 * w["6m weekly"], color=ORANGE, lw=1.4, label="latest 6 months")
    ax[0].xaxis.set_major_locator(matplotlib.dates.MonthLocator((1, 7)))
    ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    ax[0].set(title="(a) Hours above 300, weekly", ylabel="% of station-hours")
    ax[0].set_ylim(0, 12)
    ax[0].legend(loc="upper center", fontsize=7)
    lines = (("All|0", "own", BLUE, "all years"), ("6m|0", "own", ORANGE, "latest 6 months"), ("All, computed", "own", AQUA, "computed AQI"))
    ax[1].plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
    for m, k, c, lab in lines:
        ax[1].plot(*curves(P[m, k].to_numpy(float), e), "o-", ms=3, lw=1.2, color=c, label=lab)
    ax[1].set(title="(b) Reliability, no map", xlabel="Stated probability", ylabel="Observed share", xlim=(0, 1), ylim=(0, 1))
    ax[1].legend(fontsize=6.4, loc="upper left", bbox_to_anchor=(0, 1), handlelength=1.2, borderaxespad=.1)
    for m, k, c, lab in (("All|0", "weekly", BLUE, "all years"), ("6m|0", "weekly", ORANGE, "latest 6 months"), ("Logistic", "weekly", AQUA, "logistic")):
        o = np.argsort(-P[m, k].to_numpy(float), kind="stable")
        tp = np.cumsum(e[o])
        i = np.unique(np.linspace(500, len(e) - 1, 400).astype(int))
        i = i[tp[i] / tp[-1] < .999]
        ax[2].plot(tp[i] / tp[-1], tp[i] / (i + 1), color=c, lw=1.6, label=lab)
    ax[2].set(title="(c) Precision and recall", xlabel="Share of high hours found", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax[2].legend(fontsize=7, loc="lower left")
    save(f, "article_final")


def warnings():
    R = pd.read_csv("results/pub_warnings.csv")
    f, ax = plt.subplots(1, 2, figsize=(6.6, 2.8))
    mark = {"advisory": "o", "balanced": "s", "intervention": "^"}
    for (m, c) in (("All", BLUE), ("6m", ORANGE), ("Logistic", AQUA)):
        for twice in (False, True):
            r = R[(R["model"] == m) & (R["two in a row"] == twice)]
            for x in r.itertuples():
                k = mark[x.goal.split()[0]]
                ax[0].plot(100 * x.detected, 100 * x.precision, k, ms=7, mfc="white" if twice else c, mec=c, mew=1.4)
                ax[1].plot(R.loc[x.Index, "false alarm hours per station-week"], 100 * R.loc[x.Index, "episodes detected"], k, ms=7, mfc="white" if twice else c, mec=c, mew=1.4)
    ax[0].set(xlabel="New high hours warned of (%)", ylabel="Precision (%)", title="(a) By hour")
    ax[1].set(xlabel="False alarm hours per station and week", ylabel="Episodes warned of (%)", title="(b) By episode")
    ax[1].set_xlim(0)
    H = [plt.Line2D([], [], ls="", marker="s", color=c, label=n) for n, c in (("all years", BLUE), ("latest 6 months", ORANGE), ("logistic", AQUA))] + [plt.Line2D([], [], ls="", marker=k, mfc="none", mec=INK, label=n) for n, k in mark.items()] + [plt.Line2D([], [], ls="", marker="D", mfc="white", mec=MUTED, label="hollow: two in a row")]
    f.legend(handles=H, loc="lower center", ncol=4, fontsize=7.5)
    f.tight_layout(rect=(0, .14, 1, 1))
    f.savefig("results/figures/article_warnings.png")
    plt.close(f)


if __name__ == "__main__":
    coverage()
    final()
    warnings()
