"""Figures for the severe-pollution section."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.grid": True, "grid.color": "#ececec",
                     "axes.axisbelow": True, "axes.labelcolor": SOFT, "xtick.color": SOFT, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
LABEL = {"Exceedance model": "Risk classifier", "+ regional inputs": "+ regional inputs", "+ weather forecasts": "+ weather forecasts",
         "Patch transformer": "Patch transformer", "Graph transformer": "Graph transformer"}
MAPS = {"fixed map": (ORANGE, "s", "fixed map"), "rolling map": (BLUE, "o", "rolling map"), "own probability": (INK, "D", "own probability")}


def differences():
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 5), sharex=True, gridspec_kw={"height_ratios": [4, 5]})
    for a, per, title in ((ax[0], 2019, "July 2019 to June 2020"), (ax[1], 2026, "July to December 2026")):
        d = pd.read_csv(f"results/severe_followup_{per}_h24.csv").set_index(["model", "map"])
        names = [n for n in LABEL if (n, "fixed map") in d.index]
        for j, n in enumerate(names):
            for k, (m, (c, mk, lab)) in enumerate(MAPS.items()):
                r = d.loc[(n, m)] * 1000
                y = -j + (1 - k) * .24
                a.plot([r["low95"], r["high95"]], [y, y], color=c, lw=1.3)
                a.plot(r["diff"], y, mk, color=c, ms=4, mec="white", mew=.5, label=lab if j == 0 else None)
        a.axvline(0, color=INK, lw=.8, ls="--")
        a.set_yticks([-j for j in range(len(names))], [LABEL[n] for n in names])
        a.set_title(title)
        a.grid(axis="y", visible=False)
    ax[1].set_xlabel("Brier score difference from the current hybrid (×1000)\n← better                                            worse →")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(.55, 1.02), handletextpad=.2, columnspacing=1)
    plt.tight_layout(rect=(0, 0, 1, .98))
    plt.savefig("results/figures/severe_difference.png")
    plt.close()


def reliability():
    d = pd.read_csv("results/severe_reliability_2026_h24.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=.8)
    for m, how, c, mk, lab in (("Current hybrid forecast", "fixed map", ORANGE, "s", "Current hybrid, fixed map"), ("+ weather forecasts", "own probability", BLUE, "o", "Risk classifier + weather, own"),
                               ("Graph transformer", "own probability", INK, "D", "Graph transformer, own")):
        x = d[(d.model == m) & (d["map"] == how)]
        ax.plot(x.forecast, x.observed, mk + "-", color=c, lw=1.4, ms=4, mec="white", mew=.5, label=lab)
    ax.set(xlabel="Forecast probability of AQI above 300", ylabel="Observed share", xlim=(0, 1), ylim=(0, 1.32), yticks=[0, .2, .4, .6, .8, 1])
    ax.legend(loc="upper left", fontsize=6.8)
    plt.tight_layout()
    plt.savefig("results/figures/severe_reliability.png")


def winter():
    d = pd.read_csv("results/winter_weekly.csv", parse_dates=["week"])
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    x = d["week"]
    ax.fill_between(x, 0, d["observed"] * 100, color="#dddddd", lw=0, label="Observed share")
    for c, col, st, lab in (("Risk model 2025, own", ORANGE, "-", "Trained Feb–Jul 2025, own"), ("Hybrid, fixed map", ORANGE, ":", "Hybrid, map from Aug–Sep"),
                            ("Hybrid, weekly map", BLUE, ":", "Hybrid, map refitted weekly"), ("Risk model 2015-18, own", BLUE, "-", "Trained 2015–2018, own")):
        ax.plot(x, d[c] * 100, st, color=col, lw=1.6, label=lab)
    ax.set(ylabel="Risk of AQI above 300 (%)", ylim=(0, 62), xlim=(x.iloc[0], x.iloc[-1]), yticks=range(0, 51, 10))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    ax.legend(fontsize=6.3, ncol=2, loc="upper center", columnspacing=1, handlelength=1.8)
    plt.tight_layout()
    plt.savefig("results/figures/winter_weekly.png")
    plt.close()


def worth():
    names = {"Risk model 2015-18": (BLUE, "-", "Risk classifier, 2015–2018"), "+ weather forecasts": (ORANGE, "-", "Risk classifier, 2025 + weather"), "Current hybrid forecast": (INK, "--", "Hybrid, weekly map")}
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.6))
    a, v = pd.read_csv("results/precision_recall_winter.csv"), pd.read_csv("results/value_winter.csv")
    for n, (c, st, lab) in names.items():
        g = a[a["model"] == n]
        ax[0].plot(g["recall"] * 100, g["precision"] * 100, st, color=c, lw=1.5, label=lab)
        g = v[v["model"] == n]
        ax[1].plot(g["cost_loss"], g["value"], st, marker="o", ms=3, color=c, lw=1.5)
    w = pd.read_csv("results/warnings_winter.csv").iloc[0]
    ax[0].axhline(100 * w["events"] / w["hours"], color=GREY, lw=.8, ls=":")
    ax[0].set(xlabel="Hours above 300 detected (%)", ylabel="Alerts that were right (%)", xlim=(0, 100), ylim=(0, 100), title="(a) Precision and recall")
    ax[0].legend(fontsize=6.8)
    ax[1].axhline(0, color=INK, lw=.7)
    ax[1].set(xlabel="Cost of acting / loss avoided", ylabel="Relative value", title="(b) Value of acting on the forecast", ylim=(-.2, 1))
    plt.tight_layout()
    plt.savefig("results/figures/warning_value.png")
    plt.close()


if __name__ == "__main__":
    winter()
    worth()
    differences()
    reliability()
