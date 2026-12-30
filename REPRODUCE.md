# How to reproduce the study

## What you need

- Python 3.11 or later. Exact package versions are in [`requirements-lock.txt`](requirements-lock.txt).
- The full run was done on a 4-core CPU with 15 GB of memory. No GPU is needed.
- `station_hour.csv` in `data/`. See [data/README.md](data/README.md).

```bash
pip install -e ".[dev]"
```

## Stages

Run them in this order. Each stage uses files from the ones before it.

| Command | What it does | Downloads |
|---|---|---|
| `python run.py core` | Features, leakage audit, forecasts, ranges and alerts on 2015–2020 data | – |
| `python run.py recent` | 2025–2026 readings and weather forecasts; tests the old model on them | About 150,000 small files |
| `python run.py risk` | Risk of AQI above 300, neural baselines, winter test. The transformers take several hours on a CPU | – |
| `python run.py holdout` | 2020–2024 holdout, leakage checks, website data | 1.2 GB |
| `python run.py published` | Models trained on the published AQI, and the final test | – |
| `python run.py paper` | Builds the article and supplement in Word from `results/` | – |

- `python run.py all` runs everything.
- Add `--dry-run` to see the commands without running them.
- If a run stops, continue with `--from` and the script number, for example `python run.py risk --from 23`.

You can rebuild the paper without any data, because `results/` is in the repository.

## Check your copy

- `pytest` runs the automated tests. One of them corrupts all future data and confirms that no past feature changes.
- `python scripts/35_leakage_checks.py` runs the leakage checks on the real tables. Each must also catch a planted leak. It needs the data.
- [`results/data_checksums.json`](results/data_checksums.json) and [`results/experiment_settings.json`](results/experiment_settings.json) hold the data checksums and all settings.

## Good to know

- New downloads include newer readings, so results on recent data can differ from the paper. Neural network results can also differ slightly between machines.
- `scripts/45_cleaning_effect.py` is not part of a stage. It compares results before and after the sensor cleaning was corrected, and needs the earlier version of `results/`.
- The plans for the tests, with the date each was fixed, are in [PROTOCOL.md](PROTOCOL.md).
