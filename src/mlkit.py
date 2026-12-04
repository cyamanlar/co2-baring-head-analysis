"""Machine-learning counterparts of the summary-measure analysis.

    statistics (co2stats.py)                 ML counterpart (mlkit.py)
    trend line, mean level, skewness         trend + harmonic regression vs gradient boosting,
                                             scored by rolling-origin forecasts
    schematic plot, inner/outer fences       anomaly detection: robust z-score and Isolation Forest
                                             on de-seasonalised residuals
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------- features
def design(t, month, trend_degree=2, harmonics=2):
    """Statistical design matrix: polynomial trend in t (years) plus
    sin/cos of the annual cycle (harmonic analysis)."""
    cols = {f"t{p}": t ** p for p in range(1, trend_degree + 1)}
    for k in range(1, harmonics + 1):
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * month / 12)
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * month / 12)
    return pd.DataFrame(cols)


def ml_features(t, month):
    """Features for a tree model: time plus the month as a cyclic variable."""
    return pd.DataFrame({"t": t, "sin1": np.sin(2 * np.pi * month / 12),
                         "cos1": np.cos(2 * np.pi * month / 12)})


# ---------------------------------------------------------------- models
class SeasonalNaive:
    """Baseline: value of the same month one year earlier + mean annual growth."""
    def fit(self, t, month, y):
        self.hist = pd.Series(y, index=np.floor(t * 12).astype(int))
        self.growth = np.polyfit(t, y, 1)[0]
        return self

    def predict(self, t, month):
        key = np.floor(t * 12).astype(int)
        out = []
        for k, tt in zip(key, t):
            lag = k - 12
            while lag not in self.hist.index and lag > self.hist.index.min():
                lag -= 12
            years = (k - lag) / 12
            out.append(self.hist.get(lag, self.hist.iloc[-1]) + self.growth * years)
        return np.array(out)


class HarmonicTrend:
    """Least-squares trend + harmonics (the classical model)."""
    def __init__(self, trend_degree=2, harmonics=2):
        self.deg, self.h = trend_degree, harmonics

    def fit(self, t, month, y):
        self.t0 = t.mean()
        self.m = LinearRegression().fit(design(t - self.t0, month, self.deg, self.h), y)
        return self

    def predict(self, t, month):
        return self.m.predict(design(t - self.t0, month, self.deg, self.h))


class Boosting:
    """Gradient boosting on (time, month). Trees cannot extrapolate a trend."""
    def fit(self, t, month, y):
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                               random_state=0).fit(ml_features(t, month), y)
        return self

    def predict(self, t, month):
        return self.m.predict(ml_features(t, month))


class HybridBoosting:
    """Physics/statistics first, ML second: harmonic-trend model for the
    deterministic part, gradient boosting on its residuals (lag features)."""
    def fit(self, t, month, y):
        self.base = HarmonicTrend().fit(t, month, y)
        r = y - self.base.predict(t, month)
        self.m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=2,
                                               min_samples_leaf=15, random_state=0)
        self.m.fit(ml_features(t, month)[["sin1", "cos1"]], r)
        return self

    def predict(self, t, month):
        return self.base.predict(t, month) + self.m.predict(ml_features(t, month)[["sin1", "cos1"]])


def rolling_forecast(t, month, y, models, horizon=12, n_origins=6, step=6):
    """Rolling-origin evaluation: train on everything before the origin,
    forecast the next `horizon` months, move the origin by `step` months."""
    rows = []
    n = len(y)
    for o in range(n_origins):
        cut = n - horizon - (n_origins - 1 - o) * step
        tr, te = slice(0, cut), slice(cut, cut + horizon)
        for name, make in models.items():
            m = make().fit(t[tr], month[tr], y[tr])
            e = y[te] - m.predict(t[te], month[te])
            rows.append(dict(model=name, origin=cut, rmse=np.sqrt(np.mean(e ** 2)),
                             mae=np.mean(np.abs(e)), bias=e.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- anomalies
def robust_z(r):
    """(r - median) / (1.4826 * MAD): the robust version of a z-score."""
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    return (r - med) / mad


def isolation_scores(features, contamination=0.03, seed=0):
    """Isolation Forest: anomalies are points that random splits isolate quickly."""
    iso = IsolationForest(n_estimators=500, contamination=contamination, random_state=seed)
    flag = iso.fit_predict(features) == -1
    return flag, -iso.score_samples(features)
