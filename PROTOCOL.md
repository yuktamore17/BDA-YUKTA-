# Protocol for the severe-pollution study

Written on 28 December 2026, before any of the models below were trained. The test periods had already been used in the earlier parts of this project, so this is a plan fixed in advance for new models, not a blind test.

**Question.** Can AQI forecasts be trusted when it matters most, when the AQI goes above 300?

## Models

1. *Current approach*: the point forecast (hybrid or LightGBM), turned into a probability with isotonic regression.
2. *Exceedance model*: LightGBM classifier for P(AQI > 300 at t + h), same inputs.
3. *Exceedance model with regional inputs*: adds the share of other stations above 200 and 300 and their upper quantiles.
4. *With weather forecasts* (2025–2026 only): adds NOAA GFS forecasts of wind, temperature, humidity and mixing height that were available at the forecast time.
5. *Weighted point forecast*: LightGBM with a larger absolute-error weight on high outcomes.
6. *Deep baselines*: a patch transformer per station, and the same network with attention between nearby stations.

## Rules

- Same chronological splits as the paper. Early stopping uses the gate blocks; probabilities, weights and thresholds are set on the calibration blocks. The test period is scored once per model.
- Weather forecasts count as available six hours after the start of the GFS run.
- Trained models use three seeds. Differences carry 95% intervals from a bootstrap over whole weeks.

## Measures

- Main: Brier score for AQI > 300 at 24 h, over all test hours.
- Also: average precision; detection at the same number of alerts as the current calibrated rule; the same measures for hours when the AQI is at most 300 at the forecast time; overall MAE for point forecasts.
- Error on hours that turned out severe is reported but is not used to pick a winner, because selecting on the outcome rewards models that always forecast too high.

**Success** means a lower Brier score than the current approach at 24 h with an interval that excludes zero, in both 2019–2020 and 2026. Any other result is reported as it is.

## Follow-up, added after the first results

Written on 28 December 2026 after the results of models 1 to 5 were known, and before any follow-up was run. It is exploratory.

**Why.** On 2026 data the exceedance models ranked risky hours better but their probabilities were not clearly better. Their probabilities were set on April to June, when severe hours are rare.

**Rolling recalibration.** At the start of each week, every model's probability map is refitted on the forecasts of the last eight weeks whose outcomes have already arrived. Until eight weeks of the test period have passed, the calibration blocks fill the gap. The window is fixed at eight weeks and is not tuned. All models, including the current approach, get the same treatment.

**Where errors come from.** Brier scores are split by season, by region (Indo-Gangetic Plain or elsewhere), by the pollutant that sets the AQI at the forecast time and, for 2026, by forecast mixing height. These splits describe the results and are not used to choose a model.

**Own probabilities**, added after the rolling results were seen: models trained as classifiers are also scored on their own output, with no map fitted afterwards. They are compared with the current approach under the rolling map. This check was prompted by the first results, so it is exploratory too.

## Confirmatory winter test

Written on 28 December 2026 after an outside review, and pushed before any model below was trained or scored.

**Hypothesis.** The one procedure selected in the exploratory follow-up is the classifier for P(AQI > 300) with regional inputs and GFS weather forecasts, used with its own probability. At 24 h it has a lower Brier score than the hybrid point forecast under the rolling map.

**Test period.** Forecasts made from 1 October 2025 whose outcome falls before 1 April 2026: one full post-monsoon and winter season. No model in this project has been scored on it. It is not fully untouched: these months were training data for the July to December 2026 test, and monthly counts of high-pollution hours had been seen.

**Procedure.** Everything is kept as it was, only the dates move. Training: February to July 2025. Gate and calibration: alternating 14-day blocks of August and September 2025. Same inputs, same settings, three seeds, same eight-week rolling map for the hybrid. The models have therefore never seen a winter, which makes this a hard test.

**Decision.** Confirmed if the difference in Brier score is negative and its 95% interval (1,000 resamples of whole weeks) excludes zero. One primary comparison, so no correction is needed. The result is reported whatever it is.

**Secondary, not decisive.** AQI > 400 (the Severe category) with a classifier trained for that limit; the hybrid with the fixed map; 72 h; and the classifier trained on 2015–2018 applied unchanged, compared with the point forecast trained on the same years.

## Further analyses after the review

These use test periods already seen and are descriptive: block lengths of one, two and four weeks, resampling of stations, Holm correction over the comparisons in the planned test, precision and recall, alert burden, economic value, tuned boosting baselines, a linear and a convolutional network, and checks of the computed AQI and of gas units.

## Independent holdout, July 2020 to December 2024

Written on 28 December 2026 and pushed before the holdout table was built or any model below was trained. While looking for official AQI values we found a public copy of CPCB's own hourly archive (github.com/Vonter/india-cpcb-aqi). It covers July 2020 to December 2024, which no part of this project has used. So far we have looked only at the number of stations, hours and hours above 300 per year, and at how well the archive agrees with our data in periods already used (from February 2025).

**Data.** Hourly PM2.5, PM10, NO, NO2, SO2, O3 and CO, cleaned as in `aqi/recent.py`. Readings are labelled by the start of the hour, so they are moved to the end of the hour, when they are known. Every third hour is kept. The outcome is the AQI computed by the same formula as elsewhere in the paper. Every comparison is repeated with CPCB's published AQI as the outcome.

**Folds.** Eighteen calendar quarters. For each quarter, LightGBM classifiers for P(AQI > 300 at t + 24 h) with the same inputs and settings as before are trained on outcomes known before the quarter starts:

- *A, latest half year*: the six months before the quarter.
- *B, latest full year*: the twelve months before the quarter.
- *C, older full year*: twelve months that end one year before the quarter.
- *D, all*: everything since January 2018.

A, B and C get the same number of rows, drawn at random. Every fifth week of the training window is held out for early stopping and as the starting data of the weekly map. A LightGBM point forecast is also trained on window A. The *frozen* classifier is the one trained on 2015–2018 in the winter test, unchanged.

**Hypotheses**, both on the Brier score over all test hours, with 1,000 resamples of whole weeks and Holm's correction over the two:

1. *Season coverage beats recency*: C has a lower score than A, each with its own probability.
2. *The frozen classifier needs no recalibration*: with its own probability it has a lower score than the point forecast of window A under the weekly map.

Each is confirmed only if the difference is negative and its 95% interval excludes zero after correction. The results are reported whatever they are.

**Also reported, not decisive:** B, D, the weekly map for all, scores by quarter and season, AQI > 400, stations that first reported after 2018, and MAE.

**Correction, 28 December 2026, before any score was seen.** While writing an automated leakage check we found that the cleaning step in `aqi/recent.py` blanked a stuck sensor from the first repeated hour, although that is only knowable a day later. In a sample of the archive this hid 0.6% of particulate readings early and changed 0.2% of AQI inputs. Training had started; no model had been scored, and the unfinished predictions were deleted. The inputs of the holdout now drop a stuck sensor only from the 24th repeat on; outcomes keep the full cleaning. Nothing else in the plan changes. The effect on the earlier 2026 results is measured in `scripts/33_replay.py`.

**Result.** Both hypotheses are confirmed with the computed AQI (`results/holdout.csv`). With the published AQI as the outcome the first holds narrowly and the second reverses. The plan did not say whether the weekly map should then be refitted on published outcomes; both versions are reported, and the refitted one was added after seeing the first.

## Checks added after the second review

These use periods already seen and are descriptive: tail-sensitive losses for the point forecast, a replay with late and missing readings, calibration error, computing cost, explanations by season and region, and two more seeds for the frozen models.

## Checks added after the third review

Written on 29 December 2026 and pushed before any model below was trained.

**Corrections.** The 2025–2026 tables are rebuilt so that inputs drop a stuck sensor only from the 24th repeat on, as in the holdout, and every model that uses them is trained again with unchanged settings. The rows are the same ones as before plus the hours that the earlier cleaning had hidden. Results before and after are both reported.

**Outcome.** From here on the main outcome is the AQI that CPCB publishes, at limit 300. The AQI computed by the written rule is secondary. Inputs are those of the holdout plus the published AQI and its own history up to the forecast time (`scripts/38_published_table.py`).

**Development period, July 2020 to December 2024.** These quarters have been scored before, so everything here is exploratory:

- *Outcome used in training*: the same classifier trained on published or on computed values, everything since 2018.
- *Length of the training window*: the latest 3, 6, 9, 12 and 24 months, and twelve months that end a year earlier. All six get the same number of rows and the same stations (those with data in every window), inputs and settings. A second version also gives them the same share of high hours.
- *Simple methods*: station and season frequency, the current published AQI turned into a probability, logistic regression on the AQI history, and an additive spline model. All get the same weekly map as the main model.
- *Weekly map*: windows of 2, 4, 8 and 12 weeks, refitted every day, week or four weeks. Whatever wins here, the final test below keeps eight weeks and weekly.
- *Horizons* 6 h and 72 h, three seeds for the main comparisons, published inputs capped at 500, whole regions left out of training, scores by year and season and with each year left out.

**Final test.** The framework recommended by the paper is fixed as follows: LightGBM classifier for a published AQI above 300 in 24 h; trained at the start of each quarter on up to 500,000 rows from everything since January 2018; every fifth week held out for early stopping; then an isotonic map refitted weekly on the last eight weeks of published values that have arrived. Settings as in `scripts/19_severe.py`, seeds 42 to 44, scores averaged.

*Period and stations.* January 2025 to November 2026, eight quarters, only at station-hours that no model of this project has been trained or scored on: all stations until 18 February 2025, and afterwards only stations outside the 215 of the 2025–2026 data. Stations were matched by name and by their readings, because 23 names differ between the two sources. This is not a fully independent sample: the months are the same ones that other stations supplied for earlier tests, and neighbouring stations are correlated. Only the number of rows and stations has been looked at.

*Hypotheses*, all on the Brier score over all sealed station-hours:

1. The framework has a lower score than the same classifier trained on the latest six months (same size limit of 250,000 rows as in the holdout), both under the weekly map.
2. The framework has a lower score than logistic regression on the AQI history trained on the same rows, both under the weekly map.
3. The weekly map lowers the framework's score compared with its own probability.

Each is confirmed only if the difference is negative and its 95% interval excludes zero after Holm's correction over the three. The interval comes from 1,000 resamples of weeks and cities together, so that neighbouring stations are not counted as independent. The results are reported whatever they are.

**Warnings.** Thresholds are chosen on the previous four quarters of the development period only. Reported: detected hours and episodes, precision, false alarms per station and week, and the effect of asking for two forecasts in a row.

**Result of the final test, 29 December 2026** (`results/pub_final_differences.csv`). 1,466,433 forecasts at 585 stations; 1.03% of hours above 300. Hypothesis 1 is confirmed (−0.0005, 95% interval −0.0014 to −0.0001, adjusted p 0.003), hypothesis 2 is confirmed (−0.0006, −0.0013 to −0.0002, adjusted p 0.003), and hypothesis 3 is not (0.0000, −0.0001 to 0.0003, p 0.78). In the first part of the test (all stations, to 18 February 2025) the difference for hypothesis 1 has the same sign but its interval includes zero. The paper therefore no longer recommends weekly recalibration for a model that is trained on whole years and on the published AQI.

## Season-anchored correction

Written on 30 December 2026 and pushed before the correction was applied to any forecast from 2025 or 2026.

**Method** (`aqi/anchor.py`). A model trained on a few months states risks that fit the event rate of those months. We shift its log-odds by *s* (1 − *c*) max(0, logit *r*<sub>season</sub> − logit *r*<sub>train</sub>). *r*<sub>train</sub> is the share of hours above 300 in the region during the training window, *r*<sub>season</sub> the share in the same region within 15 days of the same date one year (364 days) earlier, and *c* the share of those dates of the year that the training window covers. Nothing is retrained, and no outcome of the current season is used.

**What was chosen on the development period, July 2020 to December 2024.** The strength *s* (0.3 at 24 h, 0.2 at 6 h, 0.6 at 72 h), regions rather than states or the whole country, 15 days, the upward-only rule and the factor for coverage. The full correction (*s* = 1, both directions) was tried first and was worse than none. At 24 h the pooled optimum was 0.5, which rests on autumn 2020; 0.3 is the best value without that quarter.

**Planned tests.** All compare the corrected with the uncorrected probability of the same model, on the Brier score:

1. Winter test, 24 h: the classifier trained February to July 2025, forecasts from October 2025 to March 2026, computed AQI above 300.
2. The same at 72 h.
3. Final test, 24 h: the classifier trained on the latest six months, all sealed station-hours of 2025–2026, published AQI above 300.

Each is confirmed only if the difference is negative and its 95% interval excludes zero after Holm's correction over the three; 1,000 resamples of weeks and cities together. Seeds are averaged. Secondary, not part of the claim: the comparison with the weekly map, the correction followed by the weekly map, and the comparison with models trained on whole years.

**What was known.** The uncorrected forecasts of all three tests have been scored before. In the winter test we knew that this model states too little risk, and that a correction with the *true* winter rate, which no forecaster has, helps at 24 h. In the final test high hours are rare (1%), so any gain must be small.

**Result, 30 December 2026** (`results/anchor_tests.csv`). Tests 1 and 2 are confirmed: −0.0214 (95% interval −0.0370 to −0.0076) at 24 h and −0.0534 (−0.0988 to −0.0135) at 72 h, adjusted p 0.003 for both. Test 3 is not: +0.00009 (−0.00025 to +0.00032), p 0.37. The 72 h run first stopped before scoring because the table lacks two seeds of a reference model; the reference now uses the seed it has, and nothing in the method changed.
