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
