"""SHAP analysis of the 24 h risk classifier with weather forecasts, July to December 2026.

Contributions are in log-odds and describe the model, not causes.
"""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aqi.config import SEED
from aqi.severe import GFS, REGION

M19 = importlib.import_module("19_severe")
NAMES = {"aqi": "AQI now", "gfs_hpbl": "Mixing height (forecast)", "gfs_hpbl_min": "Lowest mixing height (fc.)", "gfs_vent": "Ventilation (forecast)", "gfs_temp": "Temperature (forecast)", "gfs_wind": "Wind speed (forecast)", "gfs_rh": "Humidity (forecast)",
         "reg_q90": "Regional 90th percentile", "nat300": "Share above 300, India", "reg300": "Share above 300, region", "reg200": "Share above 200, region", "PM2.5_mean24": "PM2.5, 24 h mean", "PM10_mean24": "PM10, 24 h mean", "PM2.5": "PM2.5 now", "PM2.5_mean6": "PM2.5, 6 h mean",
         "PM10": "PM10 now", "PM10_mean6": "PM10, 6 h mean", "gfs_u": "West–east wind (forecast)", "gfs_v": "South–north wind (forecast)"}
PARTS = {"aqi_mean": "AQI, {} h mean", "aqi_std": "AQI, {} h spread", "aqi_lag": "AQI {} h ago", "aqi_trend": "AQI, {} h trend"}


def label(c):
    stem = c.rstrip("0123456789")
    return NAMES.get(c) or (PARTS[stem].format(c[len(stem):]) if stem in PARTS else c.replace("_", " "))



plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919",
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, ORANGE = "#257de0", "#f47230"

meta, X, y, M, _ = M19.load(2026, 24)
X = X[[c for c in X if c not in REGION + GFS] + REGION + GFS]                  # the order used in script 19
e = (y > 300).astype(float)
m = M19.classifier(X.iloc[M["train"]], e[M["train"]], X.iloc[M["gate"]], e[M["gate"]], SEED)
te = M["test"]
prob = m.predict_proba(X.iloc[te])[:, 1]
raw = pd.read_parquet("data/severe_raw_2026_h24.parquet", columns=["part", "+ weather forecasts|0"]).query("part == 'test'")
assert np.allclose(1 / (1 + np.exp(-raw["+ weather forecasts|0"].to_numpy(float))), prob, atol=1e-5)       # the model scored in the paper
rng = np.random.default_rng(SEED)
pick = np.sort(rng.choice(len(te), 40_000, replace=False))
Z = X.iloc[te[pick]]
C = pd.DataFrame(m.predict_proba(Z, pred_contrib=True)[:, :-1], columns=X.columns)
imp = C.abs().mean().sort_values(ascending=False)
top = list(imp.index[:12])
t = meta["Datetime"].to_numpy()[te[pick]].astype("datetime64[M]").astype(int) % 12 + 1
S = pd.DataFrame({n: C[k].abs().mean() for n, k in (("Monsoon", np.isin(t, [7, 8, 9])), ("Post-monsoon", np.isin(t, [10, 11])), ("December", t == 12))})
season = list(S)
st = pd.read_json("data/recent_stations.json").T
sid = meta["StationId"].to_numpy()[te[pick]].astype(int)
lat, lon = st["lat"].reindex(sid).to_numpy(float), st["lon"].reindex(sid).to_numpy(float)
plain = (lat > 24) & (lat < 32.5) & (lon > 74) & (lon < 88.5)
out, start = y[te[pick]], X["aqi"].to_numpy()[te[pick]]
groups = {"Indo-Gangetic Plain": plain, "Elsewhere": ~plain, "AQI later above 300": out > 300, "AQI later above 400": out > 400, "Rise from below 300 to above": (start <= 300) & (out > 300)}
for n, k in groups.items():
    S[n] = C[k].abs().mean()
S = S / S.sum()
print({n: int(k.sum()) for n, k in groups.items()})
fig, ax = plt.subplots(figsize=(3.5, 3.3))
A = 100 * S.loc[imp.index[:11]]
A.loc["weather"] = 100 * S.loc[GFS].sum()
ax.imshow(A, cmap="Blues", aspect="auto", vmin=0, vmax=A.to_numpy().max() * 1.15)
for (i, j), v in np.ndenumerate(A.to_numpy()):
    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.6, color="white" if v > .6 * A.to_numpy().max() else "#191919")
ax.set_yticks(range(len(A)), [label(c) for c in A.index[:-1]] + ["All weather forecasts"], fontsize=6.8)
ax.set_xticks(range(A.shape[1]), [{"AQI later above 300": "Later above 300", "AQI later above 400": "Later above 400", "Rise from below 300 to above": "Rises above 300"}.get(c, c) for c in A], rotation=40, ha="right", fontsize=6.8)
ax.tick_params(length=0)
for k in ax.spines.values():
    k.set_visible(False)
ax.axhline(len(A) - 1.5, color="white", lw=2)
plt.savefig("results/figures/risk_shap_groups.png")
plt.close()
S.assign(all=imp / imp.sum()).loc[imp.index].to_csv("results/risk_shap_2026.csv")
print("weather share by season", S[season].loc[GFS].sum().round(3).to_dict(), "| all", round(imp[GFS].sum() / imp.sum(), 3))

fig, ax = plt.subplots(figsize=(3.5, 3.6))
sub = rng.choice(len(Z), 4000, replace=False)
for i, c in enumerate(top):
    v, s = Z[c].to_numpy(float)[sub], C[c].to_numpy()[sub]
    r = pd.Series(v).rank(pct=True).to_numpy()
    h, edges = np.histogram(s, 60)
    d = h[np.clip(np.digitize(s, edges) - 1, 0, 59)] / h.max()
    p = ax.scatter(s, -i + rng.uniform(-.38, .38, len(s)) * np.sqrt(d), c=r, cmap="coolwarm", s=1.6, lw=0, rasterized=True)
ax.axvline(0, color="#191919", lw=.7)
ax.set_yticks([-i for i in range(len(top))], [label(c) for c in top])
ax.set_xlabel("Contribution to the log-odds of AQI above 300")
b = fig.colorbar(p, ax=ax, aspect=30, pad=.02, ticks=[.02, .98])
b.ax.set_yticklabels(["low", "high"])
b.outline.set_visible(False)
b.set_label("Value of the input", labelpad=-8)
plt.savefig("results/figures/risk_shap.png")
plt.close()

# dependence on the forecast mixing height, and two single forecasts
fig, ax = plt.subplots(3, 1, figsize=(3.5, 5.5), gridspec_kw={"height_ratios": [1.25, 1, 1]})
v, s = Z["gfs_hpbl"].to_numpy(float), C["gfs_hpbl"].to_numpy() + C["gfs_hpbl_min"].to_numpy() + C["gfs_vent"].to_numpy()
ok = np.isfinite(v)
q = np.quantile(v[ok], np.linspace(0, 1, 21))
k = np.clip(np.digitize(v, q) - 1, 0, 19)
x = [v[ok & (k == j)].mean() for j in range(20)]
lo, mid, hi = (np.array([np.quantile(s[ok & (k == j)], p) for j in range(20)]) for p in (.1, .5, .9))
ax[0].fill_between(x, lo, hi, color=BLUE, alpha=.18, lw=0, label="10th to 90th percentile")
ax[0].plot(x, mid, color=BLUE, lw=1.6, label="median")
ax[0].axhline(0, color="#191919", lw=.6)
ax[0].set(xlabel="Forecast mean mixing height (m)", ylabel="Contribution (log-odds)", title="(a) Mixing height and ventilation")
ax[0].legend(frameon=False, fontsize=6.8)
now = X["aqi"].to_numpy()[te]
et = e[te] == 1
city = pd.Series(pd.read_json("data/recent_stations.json").T["name"])
low = (now <= 250) & et
cases = []
# the missed case is the one with the median stated risk among events of October to December given under 20 %
miss = np.flatnonzero(low & (prob < .2) & (meta["Datetime"].dt.month.to_numpy()[te] >= 10))
miss = miss[np.argsort(prob[miss], kind="stable")]
for title, i in (("(b) Forecast correctly", np.flatnonzero(low)[np.argmax(prob[low])]), ("(c) Missed", miss[len(miss) // 2])):
    c = m.predict_proba(X.iloc[[te[i]]], pred_contrib=True)[0]
    base, c = c[-1], pd.Series(c[:-1], X.columns)
    big = c[c.abs().sort_values(ascending=False).index[:6]][::-1]
    c = pd.concat([pd.Series({"other": c.sum() - big.sum()}), big])                     # waterfall: from the average up to this forecast
    left = base + np.r_[0, np.cumsum(c.to_numpy())[:-1]]
    a = ax[1 + len(cases)]
    a.barh(range(7), c, left=left, color=np.where(c > 0, ORANGE, BLUE), height=.65)
    end = base + c.sum()
    assert abs(1 / (1 + np.exp(-end)) - prob[i]) < 1e-6
    a.axvline(base, color="#8a8a8a", lw=.7, ls=":")
    a.axvline(end, color="#191919", lw=.8, ls="--")
    a.set_yticks(range(7), ["All other inputs"] + [f"{label(n)} = {X[n].iloc[te[i]]:.3g}".replace("nan", "missing") for n in big.index], fontsize=6.6)
    r = meta.iloc[te[i]]
    cases.append({"case": title, "station": city[int(r["StationId"])], "origin": str(r["Datetime"]), "aqi_now": now[i], "aqi_24h": y[te][i], "probability": prob[i]})
    a.set_title(f"{title}: AQI {now[i]:.0f} → {y[te][i]:.0f}, stated risk {prob[i] * 100:.0f}%")
ax[2].set_xlabel("Log-odds: average forecast (dotted) to this one (dashed)")
plt.tight_layout()
plt.savefig("results/figures/risk_cases.png")
pd.DataFrame(cases).to_csv("results/risk_cases.csv", index=False)
print(pd.DataFrame(cases).to_string(), "\n", (imp / imp.sum()).head(12).round(3).to_string())
