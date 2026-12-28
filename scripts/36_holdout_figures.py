"""Figures of the 2020-2024 holdout and of the replay of a live system."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY, INK = "#2a6fbb", "#f47230", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})

g = pd.read_csv("results/holdout_groups.csv").query("truth == 'computed AQI' and by == 'quarter'")
w = pd.read_csv("results/holdout_weekly.csv", parse_dates=["week"])
fig, ax = plt.subplots(3, 1, figsize=(3.5, 5.0), gridspec_kw={"height_ratios": [1.25, 1, 1]})
ax[0].fill_between(w["week"], 100 * w["observed"], color="#d9d9d9", lw=0, label="Observed")
for c, name, col, ls in (("A own", "Latest half year", ORANGE, "-"), ("C own", "Older full year", BLUE, "-"), ("frozen own", "Frozen, 2015–2018", INK, ":")):
    ax[0].plot(w["week"], 100 * w[c], color=col, ls=ls, lw=1, label=name)
ax[0].set(title="(a) Stated risk and observed share above 300", ylabel="Hours (%)", ylim=(0, None), xlim=(w["week"].min(), w["week"].max()))
ax[0].legend(frameon=False, ncols=2, fontsize=6.6, loc="upper right", columnspacing=1, handlelength=1.4)
ax[0].set_ylim(0, 100 * w[["observed", "A own", "C own", "frozen own"]].to_numpy().max() * 1.45)
x = np.arange(len(g))
for a, (one, two, title) in zip(ax[1:], (("C own", "A own", "(b) Older full year minus latest half year"), ("frozen own", "pointA weekly", "(c) Frozen classifier minus recent point forecast"))):
    d = 1000 * (g[one] - g[two]).to_numpy()
    a.bar(x, d, width=.7, color=np.where(d < 0, BLUE, ORANGE))
    a.axhline(0, color=INK, lw=.7)
    a.set(title=title, ylabel="Brier diff. ×1000", xlim=(-.6, len(g) - .4))
    a.set_xticks(x, [q[-1] + ("\n" + q[:4] if q.endswith("Q1") or i == 0 else "") for i, q in enumerate(g["group"])], fontsize=6.6)
ax[2].set_xlabel("Quarter")
ax[0].xaxis.set_major_locator(matplotlib.dates.YearLocator())
ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig("results/figures/holdout.png")
