# Changelog

## 2.0.0 – 30 December 2026

- Main outcome is now the AQI that CPCB publishes, with a final test on 1.47 million unused station-hours.
- Weekly recalibration is no longer recommended for models trained on full years: the final test showed no gain.
- Sensor cleaning uses only information available at the time. All affected 2025–2026 models were trained again.
- New experiments on training windows, 6 and 72 hours ahead, regions left out, and warning settings.
- New season-anchored correction for models that have not seen the season: confirmed in two of three planned tests.
- New figures: calendar of the seasonal blind spot, and the correction with its tests.
- Shorter article, with a separate supplement.
- MIT licence for the code.
- `run.py` runs the study in stages. Results and reproduction steps have their own pages.

## 1.0.0 – 28 December 2026

- Forecasting project rebuilt without the leaked AQI category.
- Data from 2025–2026, a test of model ageing, high-pollution risk models and the 2020–2024 holdout.
- Interactive website and Google Colab notebook.

## Before 1.0

- The [first notebook](original/README.md), kept for the record.
