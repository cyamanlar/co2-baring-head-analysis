# Model card: Baring Head CO₂ forecasting and anomaly detection

**Purpose:** teaching models that compare classical trend/harmonic analysis with ML methods. Not an operational product.

**Data:** NOAA GML surface flask monthly CO₂ at Baring Head, Oct 1999 – Jan 2025, n = 275 (see [data/README.md](data/README.md)).

**Models:** seasonal naive; least-squares quadratic trend + 2 harmonics; `HistGradientBoostingRegressor` on (time, sin/cos month); hybrid (least squares + boosting on residuals); robust z-score; `IsolationForest` (500 trees, contamination 3 %) on residual level and jump.

**Validation:** rolling origin, 6 origins × 12-month horizon, training only on data before each origin.

**Metrics:** RMSE, MAE, bias, skill = 1 − RMSE/RMSE(seasonal naive).

**Main result:** trend + harmonics RMSE 0.71 ppm (skill 0.29); gradient boosting fails (RMSE 5.47 ppm) because trees cannot extrapolate.

**Limitations:** short record; 29 missing months; contamination level of the Isolation Forest is a choice, not an estimate; anomalies are not attributed to causes by the model.

**Reproduce:** `pip install -r requirements.txt` then `python scripts/ml_leg.py`.
