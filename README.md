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

Home-court advantage is estimated from prior completed non-neutral games, with shrinkage toward a 3-point prior. The four-factor regression experiment is disabled in the default projection after it underperformed the baseline in a paired recent-sample backtest.

A separate **prequential team-specific HCA residual experiment** now runs alongside the default model in the historical workflow. It learns a rolling global home residual and team-specific deviations using only completed games from earlier calendar dates, shrinks estimates toward the global mean, caps the team adjustment, and holds out every game on the same date. It writes `team_hca_residual_experiment.json`, `team_hca_residual_by_season.csv`, and a separate `team_hca_adjusted_forecasts.csv`. The workflow benchmarks those adjusted forecasts against the exact same matched market sample as the baseline, writing separate summary metrics under `data/processed/team_hca_market/`. Raw matched quote rows remain excluded from uploaded artifacts. This experiment does not change the production forecast until it is validated against the market and on later seasons. A separate expanding-season market-blend experiment now fits model-versus-market weights using only prior seasons, freezes those weights for the entire next season, and reports held-out spread and total MAE. Its summary is `data/processed/market_blend/market_blend_metrics.json`; the row-level matched output is retained locally but excluded from uploaded workflow artifacts. Because the public archive is labelled `latest_pregame`, this is not a verified closing-line or CLV test.

## Tests
GitHub Actions compiles the Python source and runs pytest on pushes and pull requests. Synthetic tests verify data normalization and arithmetic; they do not establish predictive accuracy. Real predictive performance must be evaluated against out-of-sample historical games and market baselines.


## Historical backtest automation

GitHub Actions can run a reproducible chronological backtest on downloaded ESPN data. A push touching model code, the backtest runner, dependencies, or this README triggers the workflow. The default run downloads seasons from 2022 onward and evaluates up to the latest 30,000 eligible games (a broader multi-season window). The workflow now also runs on relevant pull requests, so expanded historical validation is required before merging model changes. The run uploads forecast-level CSVs and JSON metrics as a 30-day workflow artifact. You can also start it manually from **Actions → Historical walk-forward backtest → Run workflow**, choosing a start season and game limit. This workflow downloads data only to the temporary runner; raw datasets are not committed to the repository.

## Free historical sportsbook odds archive (public CSV)

A second market-data path is available from [JDSB123/ncaam-historical-data](https://github.com/JDSB123/ncaam-historical-data). Its canonical odds CSV is publicly downloadable from GitHub and was inspected directly before integration. The inspected snapshot contains 217,151 bookmaker rows, 27,623 unique games, 207,646 rows with full-game spreads, 208,112 with full-game totals, and 202,265 with both. Coverage runs from 2020-11-25 through 2026-01-07 and includes 24 bookmaker identifiers.

**Important limitations**
- The file contains timestamped quotes but no explicit `snapshot_type=closing` marker. The importer selects each book's latest quote timestamp at or before scheduled tipoff and labels it `latest_pregame`. Do not call it a verified sportsbook closing line.
- The archive ends on 2026-01-07. It does not cover the 2026-27 season or the later 2026 dates in the model's most recent backtest.
- The source repository has no explicit license file. Treat this as local research material only; do not redistribute, republish, or bundle the CSV unless the data owner confirms permission.
- Team names and the source's home-spread sign convention must be audited against our ESPN results before interpreting market errors. Timestamp availability and market coverage can be selective.

Download a pinned snapshot (about 56 MB) to the ignored local data folder:
```bash
python scripts/fetch_public_odds_archive.py
```

Then run the market comparison after generating walk-forward forecasts:
```bash
python scripts/run_market_backtest.py --archive data/raw/market/public_ncaam_odds.csv
```

The downloader also retrieves the source team-alias map. The importer uses it to map ESPN display names into the odds archive team namespace, omitting ambiguous aliases, filters out post-tip quotes, selects the latest pregame row per event/book, preserves the quote timestamp and actual moneyline prices, and aggregates the median spread/total across books. Outputs use the existing `market_comparison_metrics.json` and matched-forecast CSV. The report identifies this source as `latest_pregame`; it is a market benchmark, not verified CLV or a profitability result. The downloader pins upstream commit `b8c207c4a663c7a4378ebd4b6f2a245549f05198` for reproducibility.

## Timestamped sportsbook closing-line evaluation

The market backtest supports the SportsDataHQ men's Division I college-basketball odds package. It contains per-book opening/closing lines and timestamped pregame captures, with historical coverage listed from 2013-14. The odds-only package is a separate purchase; the repository does not bundle or redistribute raw odds files.

1. Obtain the SportsDataHQ college basketball Odds package and download its `games` and `game_odds` tables for the seasons being evaluated.
2. Keep the supplied files outside Git (for example under `data/raw/market/`).
3. Run the forecast backtest first, then run:
   ```bash
   python scripts/run_market_backtest.py --games data/raw/market/games.parquet --odds data/raw/market/game_odds.parquet
   ```
   CSV files are also accepted.
4. The importer filters to rows explicitly marked `closing`, requires a valid UTC `captured_at`, joins by game_id, and aggregates sportsbook lines to a per-game median. The report retains the earliest/latest capture timestamps and number of books represented.

Outputs are written to `data/processed/market_comparison_metrics.json`, `market_matched_forecasts.csv`, and `timestamped_market_quotes.parquet`. The historical GitHub Actions workflow now downloads this archive and runs the market comparison after the walk-forward forecasts; it excludes the raw quote and matched-market CSV files from uploaded artifacts, retaining only summary metrics. The spread convention is the home team's handicap. Coverage and timestamp completeness must be audited before treating the matched sample as representative. A close-line benchmark does not by itself establish ROI or CLV; those require timestamped prices at the model's actual bet time, realistic limits, and vig-aware execution assumptions.

## Additional free historical market source (CBBD)

[CollegeBasketballData.com](https://collegebasketballdata.com/api-tiers) documents a free API tier with 1,000 calls per month and a no-key/no-account CSV exporter. Its historical `/lines` endpoint covers 2013-present and returns up to 3,000 games per request, with provider-level spread, total, moneyline, and opening spread/total fields. A five-season pull should fit comfortably within the free API allowance if one request per season returns complete results.

Important: the schema does **not** expose a capture timestamp or an explicit `closing` flag. Treat the non-opening `spread` and `overUnder` values as latest-recorded line candidates until their semantics and home-spread sign are verified against a known game. This is a useful independent historical market benchmark, but it is not a timestamped closing-line source and must not be used to claim CLV. The API requires a free bearer key; the web CSV exporter is documented as requiring no key or account.

To retrieve the provider rows through the free API (one month per request, cached locally):
```bash
export CBBD_API_KEY="your-free-key"
# Verify the source's spread sign on a known finished game first.
python scripts/fetch_cbbd_lines.py --start-season 2022 --end-season 2027 --spread-sign home
python scripts/run_market_backtest.py --cbbd-lines data/raw/market/cbbd/cbbd_latest_recorded_lines.csv --output-dir data/processed/cbbd_market
```

The collector uses at most about 42 monthly calls for six full seasons (fewer for the in-progress season), well inside the documented 1,000-call monthly free allowance. It stores raw responses under `data/raw/market/cbbd/raw/` and never commits the API key. The market comparison is explicitly labelled `latest_recorded`, not closing.

## Free historical sportsbook odds (DunkAPI)

The repository includes a DunkAPI collector for men's Division I closing odds. The free tier provides 500 monthly credits; daily slate queries cost 10 credits, so the collector defaults to at most 50 daily requests per run/monthly budget. It does not attempt to download the entire historical archive or exceed the free allowance.

1. Create a free key at https://dunkapi.com/data/college-basketball-odds-history.
2. Set `DUNKAPI_API_KEY` in your shell (or as a GitHub Actions secret if you later automate this job). Never commit the key.
3. Use an ESPN schedule CSV/Parquet already downloaded by the app to select dates with games:
   ```bash
   export DUNKAPI_API_KEY="your-key"
   python scripts/fetch_dunkapi_odds.py --dates-file data/raw/schedules.parquet
   ```
   Or supply `--start-date YYYY-MM-DD --end-date YYYY-MM-DD`. The default cap is 50 daily calls (500 credits); reduce it with `--max-days` or `--credit-budget` if other API usage has consumed credits. Cached dates are reused without another API call.
4. The script writes `data/raw/market/dunkapi/games.csv`, `game_odds.csv`, and raw daily JSON. These files are ignored by Git.
5. Run the existing market comparison:
   ```bash
   python scripts/run_market_backtest.py --games data/raw/market/dunkapi/games.csv --odds data/raw/market/dunkapi/game_odds.csv
   ```

The API response's per-book closing spread, total and moneyline are normalized to the existing importer schema. The returned `captured_at` is retained when present; rows without a timestamp will not qualify for the timestamped-close comparison. Daily close data is a market benchmark, not proof of positive ROI or CLV. The free API is a limited sampling path, not a free full-season bulk archive. Attribute the data source to [DunkAPI](https://dunkapi.com/data/college-basketball-odds-history).


Data source: [SportsDataHQ College Basketball Odds History](https://sportsdatahq.com/datasets/college-basketball-odds-history-dataset). The source describes its data as pregame-only, captured before tip-off, with UTC capture times. Review its current licence before use.


## Prequential spread residual-shape experiment

The historical workflow also runs a research-only signed-margin calibration experiment. It estimates prior-date residual corrections separately by predicted-margin bucket and neutral/non-neutral venue, applies recency weighting and effective-sample shrinkage, and caps the adjustment. Entire calendar dates are held out before residuals are added to the training history. The experiment writes `margin_shape_experiment.json` and `margin_shape_adjusted_forecasts.csv`, then benchmarks the adjusted forecasts against the exact same public latest-pregame market sample as the baseline under `data/processed/margin_shape_market/`. It does not alter the default projection. It must demonstrate stable held-out gains against market lines before any production consideration.
