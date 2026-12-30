# Detailed results

Every number here comes from a file in [`results/`](results/). The [paper](paper/Leakage_Aware_AQI_Article.pdf) and its [supplement](paper/Supplement.pdf) give the methods and uncertainty.

**Contents:** [Leakage](#what-the-leak-was-worth) · [2019–2020 test year](#results-on-the-test-year) · [2026](#does-it-still-work-today) · [High-pollution risk](#can-the-risk-of-high-pollution-be-trusted) · [What did not work](#what-did-not-work) · [Limits](#limits)

## What the leak was worth

The [first version](original/) reported R² = 0.94, but one of its inputs was the AQI category, which is computed from the AQI it had to predict. Rebuilding that experiment and removing the shortcut shows how much it mattered:

| Test | R² with the category input | R² without it |
|---|---|---|
| Random rows (original design) | 0.95 | **0.78** |
| Later dates | 0.90 | **0.56** |
| New stations | 0.94 | **0.71** |

A lookup table that sees *only* the category, with no sensor data, scores 0.92. The first version also dropped every incomplete row, which kept 8% of the data and 20 of the 110 stations.

## Results on the test year

**Accuracy.** Mean absolute error in AQI points; lower is better.

| Model | 1 h | 6 h | 24 h | 72 h |
|---|---|---|---|---|
| Persistence (no change) | 3.12 | 16.06 | 33.09 | 49.47 |
| GRU (trained on a 300,000-row sample) | 2.96 | 12.93 | 30.87 | 47.21 |
| LightGBM | 2.57 | 11.90 | 30.14 | 43.94 |
| Wide & Deep | 2.50 | 11.96 | 29.89 | 43.46 |
| **Hybrid (equal average)** | **2.50** | **11.67** | **29.55** | **43.02** |
| Improvement over persistence | 20% | 27% | 11% | 13% |

**90% ranges.** The worst gap is the largest coverage error in any AQI category, in percentage points.

| Method | Worst gap, 24 h | Worst gap, 72 h |
|---|---|---|
| One fixed margin | 10.0 | 22.6 |
| Adaptive conformal inference, one margin | 11.7 | 22.8 |
| Conformal PID, one margin | 11.5 | 22.7 |
| Adaptive conformal inference, margin per category | 2.0 | 4.7 |
| Conformal PID, margin per category | 3.6 | 5.6 |
| **Ours: simple tracking, margin per category** | **1.6** | **3.3** |

Once the published methods also get one margin per category, they score about the same as ours. The grouping makes the difference, not the update rule.

![Coverage by category and month](results/figures/interval_coverage.png)

**Alerts, 24 h ahead.** Setting the alert level on 2019 calibration data raises detection from 21% to 83% (target 80%). Precision falls from 60% to 24%, so there are more false alarms. Counted by pollution episode, it catches 83%, against 48% for the plain rule. On July to December 2026 data, the calibrated rule with the 2015–2018 model detects 71% of event hours.

## Does it still work today?

Yes. Mean absolute error on July to 24 December 2026; lower is better.

| Model | 1 h | 6 h | 24 h | 72 h |
|---|---|---|---|---|
| Persistence (no change) | 1.99 | 9.79 | 25.85 | 39.10 |
| **LightGBM trained on 2015–2018, never updated** | 1.33 | 7.62 | 23.58 | 35.52 |
| LightGBM trained on 2025–2026 | 1.31 | 7.50 | 23.39 | 35.67 |
| + weather | 1.32 | 7.49 | 23.13 | 35.20 |
| + weather + upwind stations | 1.32 | 7.45 | 23.07 | 35.10 |
| Hybrid, all inputs | 1.26 | 7.33 | 22.96 | 35.37 |

![Then and now](results/figures/then_and_now.png)

The AQI here is computed from concentrations with the official formula, because the OpenAQ archive does not include it. These errors should not be compared directly with the 2019–2020 table: the stations and the pollution levels differ.

For the retrained model at 72 h, adaptive margins cut the worst category coverage gap from 21 to 4 points. For the old model they did not: the gap went from 6 to 9 points, although overall coverage moved closer to 90%.

## Can the risk of high pollution be trusted?

"High pollution" means an AQI above 300, the official categories Very Poor and Severe. All planned tests have [plans written down first](PROTOCOL.md).

### Final test on the published AQI, January 2025 to November 2026

1,466,433 forecasts at 585 stations, 24 hours ahead. Brier score; lower is better.

| Model | Own probability | Weekly map |
|---|---|---|
| **LightGBM classifier, all years since 2018** | **0.0054** | **0.0054** |
| Same classifier, latest six months | 0.0058 | 0.0059 |
| Same classifier, trained on the computed AQI | 0.0086 | 0.0057 |
| Logistic regression | 0.0060 | 0.0060 |
| Persistence | 0.0061 | 0.0060 |

- **Two of three planned hypotheses hold.** All years beat the latest six months, and the classifier beats logistic regression. The gains are 8% and 9%.
- **Weekly recalibration did not help** this model. We recommended it earlier and no longer do. It repairs models trained on too few seasons or on the wrong target.
- **Season coverage matters, age does not.** With equal sample size (2020–2024), six months of training score 0.0364, twelve months 0.0250, and twelve months that end a year earlier 0.0249.
- **The target matters.** The AQI computed by the written formula passes 300 in 55% more hours than the published AQI.
- **What to use:** train on whole years and on the published AQI.

### Season-anchored correction

For a model trained on too few months. Brier score; lower is better.

| Test | Uncorrected | Corrected | Weekly map | Trained on whole years | Planned test |
|---|---|---|---|---|---|
| Winter 2025–26, 24 h | 0.0915 | **0.0701** | 0.0647 | 0.0533 | Confirmed (−23%) |
| Winter 2025–26, 72 h | 0.1403 | **0.0869** | 0.0925 | 0.0758 | Confirmed (−38%) |
| Final test 2025–26, 24 h | 0.0058 | 0.0059 | 0.0059 | 0.0054 | Not confirmed (+2%) |

- The weekly map needs outcomes from the same season. The correction needs only last year's counts, so it works from the first day.
- Applied in full, as the textbook rule says, the shift made 24 h forecasts worse on 2020–2024 data (0.0363 against 0.0318). A partial, upward-only shift helped (0.0284).
- It is a stopgap. A model trained on whole years is still better.

![Season-anchored correction](results/figures/article_anchor.png)

### Earlier holdout on the computed AQI, July 2020 to December 2024

Brier score 24 hours ahead; lower is better. The last column scores the same forecasts against the AQI that CPCB published, after refitting the weekly map on published values.

| Model | Own probability | Weekly map | Weekly map, published AQI |
|---|---|---|---|
| Classifier trained on the latest half year | 0.0415 | 0.0340 | 0.0271 |
| Classifier trained on an older full year | **0.0314** | 0.0317 | 0.0245 |
| Classifier trained on all data since 2018 | 0.0304 | 0.0306 | 0.0236 |
| Classifier frozen since 2018 | **0.0312** | 0.0312 | 0.0238 |
| Point forecast trained on the latest half year | – | 0.0331 | 0.0249 |

- **Both planned hypotheses hold.** Full seasons in training beat fresher data, and the frozen classifier beats the recent point forecast.
- Most of the first gain (82%) comes from autumn 2020 and 2021. A point forecast trained on all data matches the frozen classifier (0.0311).
- **The published AQI follows a different rule.** CPCB's hourly values average hourly sub-indices, so they exceed 300 less often than the written formula. Against them, the frozen classifier's own probabilities are too high (0.0327) until they are refitted weekly.

![Independent holdout](results/figures/holdout.png)

### The winter test that led to it

**The winter test overturned our own earlier finding.** On July to December 2026 the best model was a risk classifier with weather forecasts, used without correction. On October 2025 to March 2026, a winter no model had been scored on, the same procedure failed, because its training months held only a few winter days. Brier score 24 hours ahead; lower is better:

| Model on the winter test | Brier score | Stated risk (observed: 20%) |
|---|---|---|
| Risk classifier trained February to July 2025, own probability (the planned choice) | 0.092 | 11% |
| Hybrid, probabilities set once in August and September | 0.086 | 13% |
| Hybrid, probabilities refitted weekly | 0.061 | 21% |
| **Risk classifier trained on 2015–2018, own probability** | **0.053** | 21% |

![Stated and observed risk by week](results/figures/winter_weekly.png)

This suggested that training data covering every season matter more than recent data. The two tests above confirmed it.

**Warnings still raise many false alarms.** With as many alerts as events, the best model finds 45% of new hours above 300, and 45% of its alerts are right.

### The earlier planned test

The table shows the Brier score for "AQI above 300, 24 hours ahead"; lower is better. *Fixed* probabilities are set once on earlier months, *weekly* ones are refitted on recent outcomes, and *own* ones come straight from the model.

| Model | 2019–20 fixed | 2019–20 weekly | 2019–20 own | 2026 fixed | 2026 weekly | 2026 own |
|---|---|---|---|---|---|---|
| Current hybrid | 0.0385 | 0.0367 | – | 0.0321 | 0.0312 | – |
| Risk classifier | 0.0369 | 0.0360 | 0.0362 | 0.0332 | 0.0304 | 0.0301 |
| + regional inputs | 0.0366 | 0.0359 | 0.0361 | 0.0329 | 0.0306 | 0.0305 |
| **+ weather forecasts** | – | – | – | 0.0327 | 0.0300 | 0.0298 |
| Patch transformer | 0.0370 | 0.0364 | 0.0362 | 0.0335 | 0.0336 | 0.0392 |
| Graph transformer | 0.0387 | 0.0374 | 0.0383 | 0.0342 | 0.0349 | 0.0426 |

- **The planned test was passed in 2019–2020 but not in 2026.**
- Weather forecasts helped in 2026 once probabilities were refitted weekly or taken straight from the model. The second option is the one that failed in winter.
- **The transformers were overconfident in 2026.** Linking nearby stations did not help them.
- At 72 h no model was clearly better than the hybrid at its best.

![Differences from the current hybrid](results/figures/severe_difference.png)

### What did not work

- **High pollution is forecast too low.** When the AQI went above 300, 24 h forecasts were 32 points too low on average in 2019–2020. In 2026 the hybrid's error on those hours was 54.1, against 53.4 for assuming no change.
- **Changing the loss function only moves the error.** Weighting high hours cuts the low bias from 40 to 28 points in 2026, but the model does not rank hours clearly better.
- **Late readings hurt.** With readings 6 hours late, the 2026 Brier score rises from 0.031 to 0.036. A failed PM2.5 sensor lowers detection from 70% to 58%.
- A neural gate, a tuned global weight and online re-weighting gave no consistent gain over the equal average.
- Adaptive alert thresholds raised more alerts without a better trade-off.
- The upwind-neighbour input gave no clear gain at 24 and 72 h.
- State-neighbour and calendar features slightly *hurt* LightGBM at 24 h.

## Limits

- This is a research project, not a warning service. Do not use it for health decisions.
- There are no traffic inputs, and weather forecasts are used only in the high-pollution study.
- The recent data hold two high-pollution seasons. The winter months had been training data before, so that test was unscored but not fully blind.
- The point forecasts and the earlier tests use a computed AQI; only the final test and its development use CPCB's published values. The AQI column of the 2015–2020 file also appears to be computed by its compiler.
- The final test uses unused station-hours, but the same months were used at other stations, and it is not a live trial.
- The earlier holdout covers 24 h only, with one random seed. Its yearly number of high hours was known before the plan was written.
- Point results average three random seeds; ranges and alerts use one.
- The alert target holds over the year, not every month: 24 h detection ranged from 26% to 93%.
- The gain over persistence at 72 h fell from 15% to 4% after the lockdown began.
