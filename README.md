# Leakage-aware air quality forecasting under changing conditions

Forecasts the Air Quality Index (AQI) 1, 6, 24 and 72 hours ahead at 109 Indian monitoring stations, using 2.59 million hourly records from 2015 to 2020, then checks the models on data up to 24 December 2026 and studies the risk that the AQI published by CPCB exceeds 300. The final procedure was fixed in advance and tested on 1.47 million station-hours that no model had used.

- **Paper (simple one-column format):** [PDF](paper/Leakage_Aware_AQI_Article.pdf) · [Word](paper/Leakage_Aware_AQI_Article.docx)
- **Supplement:** [PDF](paper/Supplement.pdf) · [Word](paper/Supplement.docx)
- **Interactive website:** [`docs/`](docs/) (see [Website](#website))

![24-hour forecasts during a Delhi pollution episode](results/figures/episode_example.png)

## Why this version exists

The [first version](original/) reported R² = 0.94, but one of its inputs was the AQI category, which is computed from the AQI it had to predict. Rebuilding that experiment and removing the shortcut shows how much it mattered:

| Test | R² with the category input | R² without it |
|---|---|---|
| Random rows (original design) | 0.95 | **0.78** |
| Later dates | 0.90 | **0.56** |
| New stations | 0.94 | **0.71** |

A lookup table that sees *only* the category, with no sensor data, scores 0.92. The first version also dropped every incomplete row, which kept 8% of the data and 20 of the 110 stations.

## What is new

1. **Leakage audit** that measures the effect of each shortcut.
2. **Real forecasting task.** Models train on 2015–2018 and are tested on July 2019 to June 2020. The test year includes the COVID-19 lockdown and 32 stations with no training data.
3. **Prediction ranges with a margin per AQI category**, updated online using only outcomes that have already arrived, and compared with two published methods under the same delay ([`aqi/conformal.py`](aqi/conformal.py)).
4. **A test of model ageing.** A LightGBM model trained on 2015–2018 is run unchanged on July to December 2026 and compared with models trained on recent data, with station weather and an upwind-neighbour input added ([`aqi/recent.py`](aqi/recent.py)).
5. **A final test of a frozen procedure on the published AQI**, with [hypotheses published before training](PROTOCOL.md), and a controlled experiment on how much training data must cover ([`scripts/39_published_models.py`](scripts/39_published_models.py)).
6. **Earlier holdout, 2020–2024.** Two hypotheses, fixed and [published before the data were built](PROTOCOL.md), tested over 18 quarters ([`scripts/31_holdout.py`](scripts/31_holdout.py)).
7. **Three earlier tests of high-pollution risk** with plans fixed in advance, archived NOAA weather forecasts, tuned boosting models and four neural baselines.
8. **Alerts with a set detection rate** for Very Poor air (AQI above 300).
9. **Automated leakage checks** for cleaning, features, outcomes, splits and calibration. Each must also catch a planted leak ([`scripts/35_leakage_checks.py`](scripts/35_leakage_checks.py)).
10. **Checks against CPCB's own published AQI**, and a replay with late and missing readings.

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

## Run it in Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuktamore17/BDA-YUKTA-/blob/main/AQI_Colab.ipynb)

Click the badge and run the cells in order. The notebook finds `station_hour.csv` in your Google Drive, including files shared with you.

## Run it on your computer

Needs Python 3.11 or later and [the data file](data/README.md).

```bash
pip install -e ".[dev]"
pytest
python scripts/01_build_features.py --benchmark
python scripts/02_leakage_audit.py
for h in 1 6 24 72; do python scripts/03_forecast.py --horizon $h; done
python scripts/04_ablation.py --part ablation
python scripts/04_ablation.py --part gru
for h in 1 6 24 72; do python scripts/05_intervals.py --horizon $h; done
python scripts/06_report.py
for h in 1 6 24 72; do python scripts/07_online.py --horizon $h; done
python scripts/08_alerts.py
python scripts/09_build_site.py
# recent data: downloads about 150,000 small files
python scripts/10_fetch_recent.py
python scripts/11_recent_features.py
python scripts/18_fetch_gfs.py
for h in 1 6 24 72; do python scripts/12_recent_forecast.py --horizon $h; done
# extra checks: three seeds, PM2.5, published interval methods, severe hours, alert episodes
for h in 1 6 24 72; do
  for s in 0 1 2; do python scripts/14_recent_seeds.py --horizon $h --seed $s; done
  python scripts/15_extra_baselines.py --part pm25 --horizon $h
  python scripts/15_extra_baselines.py --part sample --horizon $h
  python scripts/16_compare_intervals.py --horizon $h
done
python scripts/14_recent_seeds.py --summary
python scripts/17_diagnostics.py
# high-pollution study; the transformers take several hours on a CPU
for p in 2019 2026; do
  for h in 24 72; do python scripts/19_severe.py --period $p --horizon $h; done
  for s in 0 1 2; do
    for n in patch graph linear tcn; do python scripts/20_deep_baselines.py --period $p --seed $s --net $n; done
  done
  for h in 24 72; do python scripts/21_severe_followup.py --period $p --horizon $h; done
done
for h in 24 72; do python scripts/23_winter_test.py --horizon $h; done
python scripts/23_winter_test.py --horizon 24 --old-on-2026
python scripts/24_aqi_checks.py
for p in 2019 2026; do python scripts/25_tuned_baselines.py --period $p; done
for p in 2019 2026 winter; do python scripts/26_warning_value.py --period $p; done
python scripts/27_split_manifest.py
python scripts/28_framework_figures.py
python scripts/29_explain_risk.py
# independent holdout (downloads 1.2 GB) and checks after the second review; run 30 before 24
python scripts/30_fetch_cpcb.py
python scripts/31_holdout.py && python scripts/31_holdout.py --score
for h in 24 72; do python scripts/23_winter_test.py --horizon $h --more-seeds; done
for p in 2019 2026; do python scripts/32_tail_losses.py --period $p; done
python scripts/33_replay.py
python scripts/34_published_truth.py
python scripts/35_leakage_checks.py
python scripts/36_holdout_figures.py
python scripts/22_severe_figures.py
python scripts/13_build_live_site.py
# published AQI: development, final test and checks after the third review
python scripts/38_published_table.py
for j in main windows horizons regions final; do python scripts/39_published_models.py --job $j; done
for p in main maps windows horizons regions warnings final; do python scripts/40_published_score.py --part $p; done
python scripts/41_interval_checks.py
for p in archive definition radius; do python scripts/42_data_checks.py --part $p; done
python scripts/43_reproducibility.py
python scripts/44_article_figures.py
python paper/build_article.py paper/Leakage_Aware_AQI_Article.docx
python paper/build_paper.py paper/Supplement.docx supplement
```

The last two commands build the paper and its supplement. `scripts/45_cleaning_effect.py` compares results before and after the sensor cleaning was corrected; it needs the earlier version of `results/`. Exact package versions are in `requirements-lock.txt`, and data checksums and settings in `results/data_checksums.json` and `results/experiment_settings.json`. The full run was done on a 4-core CPU with 15 GB of memory; no GPU is needed. Neural network results can differ slightly between machines.

## Website

An animated station map with forecasts, a "beat the model" game, an AQI calculator, a week-by-week view of the winter risk test, and a replay of the 2019–2020 test year. The forecasts are saved files made from data up to 24 December 2026; the **Check for newer readings** button loads newer measurements and scores them. To make new forecasts, rerun scripts 10 to 13.

View it on your computer:

```bash
python -m http.server -d docs 8000
```

Then open <http://localhost:8000>. To put it online, go to the repository's **Settings → Pages**, choose **Deploy from a branch**, then `main` and `/docs`.

## Layout

| Folder | Contents |
|---|---|
| `aqi/` | Library: features, splits, models, gate, online learning, intervals, metrics |
| `scripts/` | The numbered experiment steps |
| `results/` | Every table and figure used in the paper |
| `docs/` | Website and its data |
| `paper/` | Paper and supplement as plain one-column documents, and the scripts that build them |
| `original/` | First notebook |
| `tests/` | Automated tests |
