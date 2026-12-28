"""Shared constants. Every date boundary used in the study lives here."""
import pandas as pd

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO",
              "SO2", "O3", "Benzene", "Toluene", "Xylene"]
HORIZONS = [1, 6, 24, 72]
BUCKET_EDGES = [50, 100, 200, 300, 400]          # CPCB category upper bounds
BUCKETS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

TRAIN_END = pd.Timestamp("2019-01-01")           # train:  target time < TRAIN_END
TEST_START = pd.Timestamp("2019-07-01")          # H1 2019: gate + calibration blocks
TEST_END = pd.Timestamp("2020-07-01")
LOCKDOWN = pd.Timestamp("2020-03-25")            # India's national COVID-19 lockdown
BLOCK_DAYS = 14                                  # alternating gate/calibration blocks
ALPHA = 0.10                                     # 90 % prediction intervals
SEED = 42
