# Leakage-aware air quality forecasting for India

Forecasts India's Air Quality Index (AQI) 1, 6, 24 and 72 hours ahead, and the risk that it passes 300 ("Very Poor"). The study asks how much of a forecast's score is real once hidden shortcuts are removed, and whether it holds up years later.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) [![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuktamore17/BDA-YUKTA-/blob/main/AQI_Colab.ipynb)

**[Paper (PDF)](paper/Leakage_Aware_AQI_Article.pdf)** · [Word](paper/Leakage_Aware_AQI_Article.docx) · **[Supplement](paper/Supplement.pdf)** · **[Detailed results](RESULTS.md)** · **[How to reproduce](REPRODUCE.md)** · [Test plans](PROTOCOL.md) · [Changelog](CHANGELOG.md)

[![Website: station map with 24-hour forecasts](results/figures/website.png)](#website)

## Main findings

1. **A leak inflated the first score.** The original model got R² = 0.95 because one input was computed from the AQI it had to predict. Without it, R² is 0.78 on random rows and 0.56 on later dates.
2. **Train on whole years.** In a final test fixed in advance, training on all years beat training on the latest six months by 8%, and logistic regression by 9%.
3. **Season coverage matters more than fresh data.** Twelve months that ended a year earlier did as well as the latest twelve.
4. **Predict the AQI that CPCB publishes.** The written formula passes 300 in 55% more hours than the published index.
5. **A model that has not seen the season can be partly repaired.** A new season-anchored correction needs only last year's counts of high hours, no retraining. In planned tests it cut the error of such a model by 23% (24 h) and 38% (72 h) in the winter of 2025–26. It did not help in the final test, where that model was not understating the risk.
6. **Warnings still raise many false alarms.** At a setting for low-cost advice, the model catches 75% of high hours, and 25% of its warnings are right.

## Final test on the published AQI, January 2025 to November 2026

1,466,433 forecasts at 585 stations, 24 hours ahead. Brier score; lower is better.

| Model | Own probability | Weekly map |
|---|---|---|
| **LightGBM classifier, all years since 2018** | **0.0054** | **0.0054** |
| Same classifier, latest six months | 0.0058 | 0.0059 |
| Same classifier, trained on the computed AQI | 0.0086 | 0.0057 |
| Logistic regression | 0.0060 | 0.0060 |
| Persistence | 0.0061 | 0.0060 |

Two of three planned hypotheses hold. The third, that weekly recalibration helps, does not: it repairs only models trained on too few seasons or on the wrong target.

![Final test](results/figures/article_final.png)

## The blind spot, and a repair for it

Trained on the latest six months, a model states too little risk every October to December (orange). Trained on all years, it does not.

![Calendar of stated minus observed risk](results/figures/article_calendar.png)

The season-anchored correction ([`aqi/anchor.py`](aqi/anchor.py)) raises the stated risk by part of last year's change in the same weeks, and only for a season that training did not cover.

![Season-anchored correction](results/figures/article_anchor.png)

More tables and figures, including the negative results, are in [RESULTS.md](RESULTS.md).

## What is new

1. **Season-anchored correction** for models that have not seen the coming season, with [tests planned before scoring](PROTOCOL.md) ([`scripts/46_season_anchor.py`](scripts/46_season_anchor.py)).
2. **Leakage audit** that measures the effect of each shortcut.
3. **Real forecasting task.** Models train on 2015–2018 and are tested on July 2019 to June 2020. The test year includes the COVID-19 lockdown and 32 stations with no training data.
4. **Prediction ranges with a margin per AQI category**, updated online using only outcomes that have already arrived, and compared with two published methods under the same delay ([`aqi/conformal.py`](aqi/conformal.py)).
5. **A test of model ageing.** A LightGBM model trained on 2015–2018 is run unchanged on July to December 2026 and compared with models trained on recent data, with station weather and an upwind-neighbour input added ([`aqi/recent.py`](aqi/recent.py)).
6. **A final test of a frozen procedure on the published AQI**, with [hypotheses published before training](PROTOCOL.md), and a controlled experiment on how much training data must cover ([`scripts/39_published_models.py`](scripts/39_published_models.py)).
7. **Earlier holdout, 2020–2024.** Two hypotheses, fixed and [published before the data were built](PROTOCOL.md), tested over 18 quarters ([`scripts/31_holdout.py`](scripts/31_holdout.py)).
8. **Three earlier tests of high-pollution risk** with plans fixed in advance, archived NOAA weather forecasts, tuned boosting models and four neural baselines.
9. **Alerts with a set detection rate** for Very Poor air (AQI above 300).
10. **Automated leakage checks** for cleaning, features, outcomes, splits and calibration. Each must also catch a planted leak ([`scripts/35_leakage_checks.py`](scripts/35_leakage_checks.py)).
11. **Checks against CPCB's own published AQI**, and a replay with late and missing readings.

## Quick start

**In the browser:** open the [Colab notebook](https://colab.research.google.com/github/yuktamore17/BDA-YUKTA-/blob/main/AQI_Colab.ipynb) and run the cells in order. It finds `station_hour.csv` in your Google Drive, including files shared with you.

**On your computer** (Python 3.11 or later):

```bash
git clone https://github.com/yuktamore17/BDA-YUKTA-.git
cd BDA-YUKTA-
pip install -e ".[dev]"
pytest
```

Add [the data file](data/README.md), then run the first stage:

```bash
python run.py core
```

`python run.py --list` shows all six stages. See [REPRODUCE.md](REPRODUCE.md) for the downloads and hardware they need.

## Website

An animated station map with forecasts, a "beat the model" game, an AQI calculator, a warning simulator, a view of the winter risk test, and a replay of the 2019–2020 test year. View it on your computer:

```bash
python -m http.server -d docs 8000
```

Then open <http://localhost:8000>. To put it online, go to the repository's **Settings → Pages**, choose **Deploy from a branch**, then `main` and `/docs`.

The forecasts are saved files made from data up to 24 December 2026. The **Check for newer readings** button loads newer measurements and scores them. To make new forecasts, rerun scripts 10 to 13.

## Layout

| Path | Contents |
|---|---|
| [`run.py`](run.py) | Runs the study in stages |
| [`aqi/`](aqi/) | Library: features, splits, models, gate, online learning, intervals, metrics |
| [`scripts/`](scripts/) | The numbered experiment steps |
| [`results/`](results/) | Tables and figures used in the paper |
| [`paper/`](paper/) | Paper, supplement and the scripts that build them |
| [`docs/`](docs/) | Website and its data |
| [`data/`](data/README.md) | Where the data come from; the files are not stored here |
| [`tests/`](tests/) | Automated tests |
| [`original/`](original/README.md) | First notebook, kept for the record |

## Limits

This is a research project, not a warning service. **Do not use it for health decisions.** It has not been tried live, and it still misses or overstates many high-pollution hours. The full list is in [RESULTS.md](RESULTS.md#limits).

## Data sources and citation

- [Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india), Kaggle
- [OpenAQ archive](https://registry.opendata.aws/openaq/), station readings from 2025 onward
- [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi), a copy of CPCB's hourly archive, Open Database License
- NOAA Global Forecast System, archived weather forecasts

To cite this work, use GitHub's **Cite this repository** button ([CITATION.cff](CITATION.cff)). To report a problem or suggest a change, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

The code is under the [MIT licence](LICENSE). The article and supplement in `paper/` (Word and PDF files) are not covered by it. The data keep the licences of their sources.
