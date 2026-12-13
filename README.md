# CBB Quant

A transparent NCAA men's college basketball forecasting and betting-research dashboard.

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Use the sidebar to download public season-level ESPN team-box and schedule Parquet files. Raw files are stored in `data/raw/` and excluded from Git. Run a local walk-forward evaluation from the Backtesting tab or `python scripts/run_backtest.py`.

## Data
- ESPN team box scores: SportsDataverse release `espn_mens_college_basketball_team_boxscores`.
- ESPN schedules: SportsDataverse release `espn_mens_college_basketball_schedules`.
- Column documentation: https://github.com/sportsdataverse/hoopR-mbb-data/tree/main/docs/datasets

Team boxes and schedules are joined on ESPN `game_id`. Schedule `neutral_site` metadata is required for home-court-aware backtesting; games without it are excluded rather than assigned a guessed venue type. Review source licensing and attribution requirements before redistribution.

## Model status
The current implementation is an interpretable baseline: box-score possession estimates, time-decayed opponent-adjusted efficiency, shrinkage for low samples, projected pace and scoring, and a provisional home-court adjustment. The backtester uses strict chronological cutoffs and holds out all games on the same date.

**This is not yet a validated betting model.** Win probabilities now include a rolling, prior-date-only residual offset separated by venue, but still use a provisional fixed 11.5-point margin standard deviation; probability dispersion and calibration must be validated out of sample. Injuries, player availability, roster continuity, rest/travel, and betting ROI are not modeled. The EV calculator is arithmetic only and depends on the probability entered. The Backtesting tab accepts a canonical closing-lines CSV and compares model forecasts with median market spread, total, and de-vigged moneyline benchmarks, including raw and rolling-offset win-probability Brier/log-loss diagnostics. Closing-line comparison alone is not CLV or ROI; price-aware bet simulation and timestamped bet/close data are still required.

## Résumé and conference context

The dashboard includes ESPN conference standings, within-conference team rankings, and conference power rankings aggregated from the model's opponent-adjusted net ratings. These are separate views: conference standings describe results, while conference power rankings describe estimated team strength.

The WAB display is a **CBB Quant estimate**, not the official NCAA WAB. It compares actual wins with the expected wins of a hypothetical bubble team facing the same opponents at the same venue, using this model's 45th-ranked team-strength profile as a proxy. Official NCAA men's WAB uses NET rank No. 45 as its bubble reference. The NCAA describes WAB as a résumé metric, not a predictive efficiency metric. It is therefore displayed separately and is not fed into score projections.

Home-court advantage is estimated from prior completed non-neutral games using each team's home-versus-away scoring-margin split, a 180-day recency half-life, and effective-sample-size shrinkage toward a league estimate and 3-point prior. Only games strictly before the prediction date are eligible; neutral and unknown-venue games are excluded. The four-factor regression experiment is disabled in the default projection after it underperformed the baseline in a paired recent-sample backtest.

Optional independent HCA research uses Bart Torvik's free per-team game log. For each team-game, actual net efficiency (OE minus DE) is compared with a neutral expectation derived from both teams' pregame adjusted offensive and defensive efficiencies. Team home and away residuals are compared using reciprocal matchup rows, strict prior-date cutoffs, recency weighting, and effective-sample-size shrinkage toward a league prior. This estimate is displayed separately in the predictor and is not fed into forecasts until chronological validation shows improvement.

## Tests
GitHub Actions compiles the Python source and runs pytest on pushes and pull requests. Synthetic tests verify data normalization and arithmetic; they do not establish predictive accuracy. Real predictive performance must be evaluated against out-of-sample historical games and market baselines.


## Historical backtest automation

GitHub Actions can run a reproducible chronological backtest on downloaded ESPN data. A push touching model code, the backtest runner, dependencies, or this README triggers the workflow. The default run downloads seasons from 2022 onward and evaluates the latest 12,000 eligible games. The run uploads forecast-level CSVs and JSON metrics as a 30-day workflow artifact. You can also start it manually from **Actions → Historical walk-forward backtest → Run workflow**, choosing a start season and game limit. This workflow downloads data only to the temporary runner; raw datasets are not committed to the repository.


## Deploy the dashboard (Streamlit Community Cloud)

1. Push this repository to GitHub (the dashboard source is `streamlit_app.py`).
2. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in with GitHub, and choose **Create app**.
3. Select repository `Dportfolio101/cbb-quant.`, branch `main`, and main file path `streamlit_app.py`.
4. Deploy. On its first launch, the app automatically downloads ESPN and Torvik history from the 2022 season onward to keep cold starts and memory use manageable. The first startup can take a few minutes.
5. The sidebar can download additional historical seasons later.

The repository includes `.streamlit/config.toml` and the Python dependencies required for deployment. ESPN and the public Torvik mirror continue to work without credentials. The optional CBBData historical T-Rank archive requires a CBBData API key: add `CBD_API_KEY = "your-key"` under **Streamlit app → Settings → Secrets**. For GitHub Actions backtests, add the same key as a repository Actions secret named `CBD_API_KEY`. The key stays server-side and is never exposed in dashboard code. If the key is absent or the API is unavailable, the app continues using the existing Torvik archive/cache. Streamlit Community Cloud deployment itself requires the repository owner to authorize the app from their Streamlit account; a GitHub commit alone cannot publish it.

**Operational note:** Streamlit Community Cloud instances have ephemeral local storage. The app re-downloads its recent source data when a fresh instance starts. Do not use the current dashboard's provisional win probabilities as betting prices; the model remains in validation.


### Optional Torvik game-log HCA research

The sidebar action **Download Torvik game logs for HCA research** retrieves public `getgamestats.php?year=...&json=1` files without a paid subscription or API key. The parser validates the upstream 31-field schema and caches each season under `data/raw/torvik_game_stats_*.json`. This dataset is distinct from the dated T-Rank rating archive. See the [hoopR Torvik game-stats field documentation](https://rdrr.io/cran/hoopR/man/torvik_game_stats.html). Torvik HCA estimates are research diagnostics only, not proven betting edge.
