# CBB Quant

A transparent NCAA men's college basketball forecasting and betting research dashboard.

## Run locally
Install dependencies with `python -m pip install -r requirements.txt`, then run `streamlit run streamlit_app.py`.

## Data
The app can download public season-level team box-score Parquet files from the SportsDataverse release into `data/raw/`. Raw files are excluded from Git. Source: https://github.com/sportsdataverse/sportsdataverse-data/releases. Review the source's current license and preserve required attribution.

## Model status
The initial baseline estimates possessions, opponent-adjusted offensive and defensive efficiency, pace, score, spread, total, and provisional win probability. It is **not a validated betting model** and does not claim profitability. Walk-forward backtesting, calibrated probabilities, market odds ingestion, lineup/injury context, and automated refresh remain future work. No betting edge should be considered reliable until those steps are complete.
