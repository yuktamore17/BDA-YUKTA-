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
