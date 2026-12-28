"""CPCB National AQI computed from hourly concentrations.

Sub-indices use 24 h means (8 h means for CO and O3) and the official breakpoints.
The AQI is the largest sub-index, needs at least three pollutants including PM2.5 or
PM10, and is capped at 500.
"""
import numpy as np
import pandas as pd

LEVELS = [0, 50, 100, 200, 300, 400, 500]
BREAKS = {                                           # ug/m3, CO in mg/m3
    "PM2.5": [0, 30, 60, 90, 120, 250, 380],
    "PM10": [0, 50, 100, 250, 350, 430, 510],
    "NO2": [0, 40, 80, 180, 280, 400, 520],
    "SO2": [0, 40, 80, 380, 800, 1600, 2400],
    "NH3": [0, 200, 400, 800, 1200, 1800, 2400],
    "CO": [0, 1, 2, 10, 17, 34, 51],
    "O3": [0, 50, 100, 168, 208, 748, 1288],
}


def cpcb_aqi(g, average="concentration"):
    """AQI for one station. `g` has an unbroken hourly index and concentration columns.

    average="concentration" follows the written rule: average the readings, then look up the sub-index.
    average="index" looks up a sub-index for every hour and averages those. It reproduces the hourly
    values CPCB publishes, which are lower near 300 when readings vary within the day.
    """
    sub = pd.DataFrame(index=g.index)
    for p, b in BREAKS.items():
        if p in g:
            w, need = (8, 6) if p in ("CO", "O3") else (24, 16)
            if average == "index":
                hourly = pd.Series(np.interp(g[p], b, LEVELS, left=np.nan), g.index)
                sub[p] = hourly.rolling(w, min_periods=need).mean()
            else:
                sub[p] = np.interp(g[p].rolling(w, min_periods=need).mean(), b, LEVELS, left=np.nan)
    pm = sub[[c for c in ("PM2.5", "PM10") if c in sub]].notna().any(axis=1)
    return sub.max(axis=1).where(pm & (sub.notna().sum(axis=1) >= 3))
