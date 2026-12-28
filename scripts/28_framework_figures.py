"""Framework diagram, and the station map with missing data."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE, INK, SOFT = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def framework():
    fig, ax = plt.subplots(figsize=(3.5, 4.1))
    ax.set(xlim=(0, 100), ylim=(0, 118))
    ax.axis("off")

    def box(x, y, w, h, head, body, edge=SOFT, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fill, ec=edge, lw=.9))
        ax.text(x + w / 2, y + h - 4.2, head, ha="center", va="center", fontsize=7, weight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 6) / 2, body, ha="center", va="center", fontsize=6.2, color=SOFT, linespacing=1.25)

    def arrow(x0, y0, x1, y1, c=SOFT, style="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.9, color=c, ls=style, shrinkA=0, shrinkB=0, mutation_scale=7))
    box(0, 97, 47, 20, "Known at time t", "pollutants and AQI up to t\nother stations at t, calendar")
    box(53, 97, 47, 20, "GFS weather forecast", "latest 00 UTC run started\nat least 6 h before t")
    box(12, 73, 76, 15, "Availability check", "purged splits, corruption test, split manifest", BLUE, "#eef5fd")
    box(0, 44, 47, 20, "Point forecast", "LightGBM + Wide & Deep\nequal average")
    box(53, 44, 47, 20, "Risk classifier", "LightGBM, P(AQI > 300)\nregion and weather inputs")
    box(0, 14, 47, 21, "90% interval", "quantile bands + one online\nmargin per AQI category", ORANGE, "#fef3ec")
    box(53, 14, 47, 21, "Risk probability", "classifier output, then a\nmap refitted every week", ORANGE, "#fef3ec")
    arrow(23, 97, 32, 88.3); arrow(77, 97, 68, 88.3)
    arrow(32, 73, 23, 64.3); arrow(68, 73, 77, 64.3)
    arrow(23, 44, 23, 35.3); arrow(77, 44, 77, 35.3)
    ax.add_patch(FancyBboxPatch((0, 0), 100, 7.5, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=SOFT, lw=.9, ls="--"))
    ax.text(50, 3.7, "Outcomes arrive at t + h, then update margins and maps", ha="center", va="center", fontsize=6, color=INK)
    arrow(23, 7.5, 23, 13.8, SOFT, "--"); arrow(77, 7.5, 77, 13.8, SOFT, "--")
    plt.savefig("results/figures/framework.png")
    plt.close()


def stations():
    st = json.load(open("data/recent_stations.json"))
    f = pd.read_parquet("data/era_recent.parquet", columns=["StationId", "aqi", "PM2.5", "PM10", "NO2", "SO2", "O3", "CO", "temp", "wind_speed"], filters=[("Datetime", ">=", pd.Timestamp("2026-07-01"))])
    share = (f["aqi"] > 300).groupby(f["StationId"]).mean() * 100
    xy = np.array([[st[s]["lon"], st[s]["lat"]] for s in share.index])
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 4.9), gridspec_kw={"height_ratios": [2.7, 1]})
    o = np.argsort(share.to_numpy())
    p = a.scatter(xy[o, 0], xy[o, 1], c=share.to_numpy()[o], cmap="Blues", vmin=-4, s=20, ec="#555555", lw=.3)
    a.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)", aspect=1.08, title=f"{len(share)} stations, July to December 2026")
    a.grid(color="#eeeeee", lw=.6)
    a.set_axisbelow(True)
    c = fig.colorbar(p, ax=a, shrink=.75, pad=.02)
    c.set_label("Hours with AQI above 300 (%)", color=SOFT)
    c.outline.set_visible(False)
    c.set_ticks([k for k in range(0, 41, 10) if k <= share.max()])
    c.ax.set_ylim(0, None)
    old = pd.read_csv("data/station_hour.csv", usecols=["AQI", "PM2.5", "PM10", "NO2", "SO2", "O3", "CO"]).dropna(subset=["AQI"])
    cols = ["PM2.5", "PM10", "NO2", "SO2", "O3", "CO"]
    m = pd.DataFrame({"2015–2020": old[cols].isna().mean(), "2026": f[cols].isna().mean()}) * 100
    m.to_csv("results/missing_share.csv")
    x = np.arange(len(cols))
    for k, (n, col) in enumerate((("2015–2020", BLUE), ("2026", ORANGE))):
        b.bar(x + (k - .5) * .36, m[n], .33, color=col, label=n)
    b.set_xticks(x, cols)
    b.set(ylabel="Missing (%)", title="Missing readings in hours with a valid AQI")
    b.grid(axis="y", color="#eeeeee", lw=.6)
    b.set_axisbelow(True)
    b.legend(frameon=False, fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig("results/figures/stations.png")
    print(m.round(1).T, share.describe())


if __name__ == "__main__":
    framework()
    stations()
