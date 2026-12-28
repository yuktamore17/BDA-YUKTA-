# Data

Download `station_hour.csv` from [Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) and put it in this folder.
The file is about 220 MB, over GitHub's 100 MB limit, so it is not stored here. Scripts also write their intermediate files to this folder.

## Recent data (2025 onward)

`python scripts/10_fetch_recent.py` downloads station readings from [OpenAQ's public archive](https://registry.opendata.aws/openaq/), from 19 February 2025 to today. It needs no account.
`recent_stations.json` lists the 219 stations it reads. The archive runs a few days behind.

The archive has no AQI, so [`aqi/index.py`](../aqi/index.py) computes it with the official formula. Before December 2026 the archive labelled gases as ppb although the numbers were in µg/m³ (mg/m³ for CO); [`aqi/recent.py`](../aqi/recent.py) handles both.

## CPCB archive (holdout and published AQI)

`python scripts/30_fetch_cpcb.py` downloads two files (1.2 GB) from [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi), a public copy of CPCB's hourly archive under the Open Database License. They are not stored here. The time stamps are labelled UTC but hold Indian time at the start of each hour; the script moves them to the end of the hour.
