# ML leg: Homework 1–2 (summary measures and reexpression)

## 1. ML question
The homework asks for the mean level and the skewness of monthly CO₂. The ML version asks two prediction questions:
- Can a model forecast the next 12 months of CO₂ at Baring Head, and which kind of model does it best?
- Which months are unusual once the trend and the seasonal cycle are removed?

## 2. Task type
Regression (time-series forecasting) and unsupervised anomaly detection.

## 3. Statistical counterpart and baselines
- **Seasonal naive** (same month last year + mean growth): the simplest baseline.
- **Trend + harmonics by least squares** (quadratic trend, two annual harmonics): the classical model from the course (trend analysis, harmonic analysis).
- **Schematic-plot fences** (Q1 − 1.5 IQR, Q3 + 1.5 IQR) from Homework 2 for outliers.

## 4. Algorithms and why
- **Gradient boosting on (time, month):** the standard strong learner for tabular data. Included on purpose to show a key ML lesson: tree models cannot extrapolate beyond the range of the training data, so they fail on a rising trend.
- **Hybrid model:** least-squares trend + harmonics for the deterministic part, boosting on the residuals. This is the standard practice in climate ML: physics/statistics first, ML for what is left.
- **Robust z-score (median, MAD):** a z-score that outliers cannot inflate.
- **Isolation Forest:** finds months that random splits isolate quickly, using two features: the residual and its month-to-month jump. It needs no distribution assumption.
- No neural networks: with 275 values a deep model would only overfit.

## 5. Features and leakage check
Time (decimal year) and the month as sin/cos. Every forecast uses only data before the forecast origin.

## 6. Validation
Rolling origin: 6 origins, 6 months apart, each forecasting the next 12 months.

## 7. Results
| Model | RMSE (ppm) | Bias (ppm) | Skill vs seasonal naive |
|---|---|---|---|
| Seasonal naive | 0.99 | +0.79 | 0 |
| Trend + harmonics (OLS) | **0.71** | +0.22 | **0.29** |
| Gradient boosting | 5.47 | +5.25 | −4.53 |
| Hybrid (OLS + boosting) | 0.71 | +0.23 | 0.28 |

Skewness of the raw data is C_s = 0.257; after removing trend and seasonal cycle it is C_s = −0.001.

Isolation Forest flags 9 months. The strongest are April–May 2016: the 2015/16 El Niño, when the global CO₂ growth rate reached a record. Only May 2016 lies outside the inner fences.

## 8. Interpretation and limits
- The classical model wins. Boosting underestimates every forecast by about 5 ppm because it predicts at most the highest values it has seen. Never use plain tree models to extrapolate a trend (a warming climate, rising CO₂, sea level).
- The hybrid adds nothing: the trend + harmonics model already captures the structure, and what remains is close to noise.
- The skewness found in Homework 1 comes entirely from the accelerating trend. The residuals are symmetric, which confirms the Homework 2 conclusion with a different method.
- The flagged months are interannual anomalies (ENSO and the carbon cycle), not measurement errors. Anomaly detection finds unusual months, and a scientist must decide what they mean.
- Gaps (29 missing months) are left as gaps; the quadratic trend does not capture multi-year variability.
