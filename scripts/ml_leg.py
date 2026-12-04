"""ML leg of Homework 1-2: machine-learning counterparts of summary measures.

  ML-1  Forecasting the next 12 months (rolling origin, 6 origins):
        seasonal naive vs trend + harmonics (statistics) vs gradient boosting (ML)
        vs hybrid (statistics + ML on residuals).
  ML-2  Where does the skewness come from? Skewness of raw data vs residuals.
  ML-3  Anomaly detection on residuals: inner fences vs robust z vs Isolation Forest.

Run from the repository root:

    python scripts/ml_leg.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import co2stats as cs  # noqa: E402
import mlkit as mk  # noqa: E402
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
ps.apply()

df = cs.load_data()
t = (df.year + (df.month - 0.5) / 12).to_numpy()          # decimal year
month = df.month.to_numpy()
y = df.co2_ppm.to_numpy()

# ------------------------------------------------------------ ML-1 forecasting
models = {
    "Seasonal naive": mk.SeasonalNaive,
    "Trend + harmonics (OLS)": mk.HarmonicTrend,
    "Gradient boosting": mk.Boosting,
    "Hybrid (OLS + boosting)": mk.HybridBoosting,
}
cv = mk.rolling_forecast(t, month, y, models)
score = cv.groupby("model", sort=False)[["rmse", "mae", "bias"]].mean()
score["skill_vs_naive"] = 1 - score.rmse / score.loc["Seasonal naive", "rmse"]
score.round(3).to_csv(RES / "ml1_forecast_scores.csv")
print("ML-1 rolling-origin 12-month forecasts\n", score.round(3).to_string(), "\n")

# one illustrative forecast from the last origin
cut = len(y) - 12
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df.date[cut - 48:], y[cut - 48:], "o-", color=ps.INK2, ms=3, lw=1, label="observed")
for (name, make), c in zip([("Trend + harmonics (OLS)", mk.HarmonicTrend),
                            ("Gradient boosting", mk.Boosting)], [ps.BLUE, ps.ORANGE]):
    m = make().fit(t[:cut], month[:cut], y[:cut])
    ax.plot(df.date[cut:], m.predict(t[cut:], month[cut:]), "-", color=c, label=name)
ax.axvline(df.date.iloc[cut], color=ps.MUTED, ls="--", lw=1)
ax.text(df.date.iloc[cut], ax.get_ylim()[1], "  forecast start", va="top", color=ps.MUTED, fontsize=8)
ax.set_ylabel("CO₂ (ppm)")
ax.set_title("Trees cannot extrapolate a trend: 12-month forecast at Baring Head")
ax.legend(loc="upper left")
fig.savefig(FIG / "ml1_forecast.png"); plt.close(fig)

# ------------------------------------------------------------ ML-2 skewness
full = mk.HarmonicTrend().fit(t, month, y)
resid = y - full.predict(t, month)
sk = pd.DataFrame({"raw CO2": cs.skewness_measures(y),
                   "residual (trend + seasonal removed)": cs.skewness_measures(resid)}).T
sk.round(3).to_csv(RES / "ml2_skewness_raw_vs_residual.csv")
print("ML-2 skewness\n", sk.round(3).to_string(), "\n")

# ------------------------------------------------------------ ML-3 anomalies
s = cs.five_number_summary(resid)
inner = (s["q25"] - 1.5 * s["iqr"], s["q75"] + 1.5 * s["iqr"])
z = mk.robust_z(resid)
feat = np.column_stack([resid, np.r_[0, np.diff(resid)]])   # level and jump of the residual
iso_flag, iso_score = mk.isolation_scores(feat, contamination=0.03)
an = pd.DataFrame({"date": df.date.dt.strftime("%Y-%m"), "co2_ppm": y, "residual": resid.round(3),
                   "outside_inner_fence": (resid < inner[0]) | (resid > inner[1]),
                   "robust_z": z.round(2), "robust_z_gt_3.5": np.abs(z) > 3.5,
                   "isolation_forest": iso_flag, "iso_score": iso_score.round(3)})
flagged = an[an.outside_inner_fence | an["robust_z_gt_3.5"] | an.isolation_forest]
flagged.to_csv(RES / "ml3_anomalies.csv", index=False)
print("ML-3 flagged months\n", flagged.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(df.date, resid, color=ps.BLUE, lw=1, label="residual (trend + seasonal removed)")
for i, f in enumerate(inner):
    ax.axhline(f, color=ps.MUTED, ls="--", lw=1, label="inner fences (Q1 ± 1.5 IQR)" if i == 0 else None)
ax.scatter(df.date[iso_flag], resid[iso_flag], s=60, facecolor="none", edgecolor=ps.ORANGE,
           lw=1.8, label="Isolation Forest", zorder=3)
zf = np.abs(z) > 3.5
if zf.any():
    ax.scatter(df.date[zf], resid[zf], s=14, color=ps.INK, label="|robust z| > 3.5", zorder=4)
ax.axhline(0, color=ps.AXIS, lw=0.8)
ax.set_ylabel("Residual (ppm)")
ax.set_title("Anomalous months after removing trend and seasonal cycle")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=3)
fig.savefig(FIG / "ml3_anomalies.png"); plt.close(fig)
