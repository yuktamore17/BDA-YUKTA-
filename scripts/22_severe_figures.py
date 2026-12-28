"""Figures for the severe-pollution section."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.grid": True, "grid.color": "#ececec",
                     "axes.axisbelow": True, "axes.labelcolor": SOFT, "xtick.color": SOFT, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
LABEL = {"Exceedance model": "Severe-risk model", "+ regional inputs": "+ regional inputs", "+ weather forecasts": "+ weather forecasts",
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
    for m, how, c, mk, lab in (("Current hybrid forecast", "fixed map", ORANGE, "s", "Current hybrid, fixed map"), ("+ weather forecasts", "own probability", BLUE, "o", "Severe-risk + weather, own probability"),
                               ("Graph transformer", "own probability", INK, "D", "Graph transformer, own probability")):
        x = d[(d.model == m) & (d["map"] == how)]
        ax.plot(x.forecast, x.observed, mk + "-", color=c, lw=1.4, ms=4, mec="white", mew=.5, label=lab)
    ax.set(xlabel="Forecast probability of AQI above 300", ylabel="Observed share", xlim=(0, 1), ylim=(0, 1.32), yticks=[0, .2, .4, .6, .8, 1])
    ax.legend(loc="upper left", fontsize=6.8)
    plt.tight_layout()
    plt.savefig("results/figures/severe_reliability.png")


if __name__ == "__main__":
    differences()
    reliability()
