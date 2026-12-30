# Contributing

Questions, corrections and ideas are welcome. Please open an issue.

**Reporting a problem:** give the command you ran, the full error message, and your Python version and operating system.

**Changing the code:**

1. Fork the repository and make a branch.
2. Install it with `pip install -e ".[dev]"`.
3. Run `pytest` before you open a pull request.

**Rules that keep the results honest:**

- A feature may use only values known at the forecast time. `tests/test_pipeline.py` checks this.
- Choose models and settings on training and calibration data, never on test data.
- Write the plan of a confirmatory test in [PROTOCOL.md](PROTOCOL.md) before training.
- Report results that did not work.
- Do not commit raw data. See [data/README.md](data/README.md).
