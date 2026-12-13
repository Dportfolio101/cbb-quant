from pathlib import Path
import os
import pandas as pd
import streamlit as st
from src.data import RAW_DIR,load_team_games,load_schedules,load_standings,load_schedule_games,prepare_games,prepare_conference_standings,download_seasons,download_current_espn_season
from src.model import ratings_as_of,predict_matchup,estimate_home_court_points
from src.resume import estimate_wab,project_end_season_wab,conference_power_ratings
from src.backtest import walk_forward_backtest,build_game_table
from src.markets import moneyline_ev,implied_probability
from src.market_backtest import compare_to_closing_market
from src.torvik import download_torvik_archives, download_cbbdata_torvik_archive, load_torvik_archive, torvik_ratings_as_of, load_current_torvik_ratings
from src.torvik_backtest import evaluate_torvik_backtest
from src.torvik_hca import load_game_stats as load_torvik_game_stats, estimate_hca as estimate_torvik_hca, compare_hca_backtest

st.set_page_config(page_title="CBB Quant",page_icon="🏀",layout="wide")
st.title("🏀 CBB Quant")
st.caption("NCAA men's basketball projections and quantitative betting research")
with st.sidebar:
    st.header("Model settings")
    st.caption("Torvik ratings and game-history data sync automatically. No manual Torvik CSV or season download is required.")
    st.caption(f"Cached data files: {len(list(RAW_DIR.glob('*.parquet')))}")
    st.caption("Cloud startup uses a smaller 2022-onward history to reduce cold-start time and memory. Current-season data refreshes daily.")
def auto_sync_data():
    """Automatically refresh all model inputs once per day, without user actions."""
    now = pd.Timestamp.now(tz="UTC")
    current_year = int(now.year + (now.month >= 7))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    marker = RAW_DIR / ".last_auto_sync"
    fresh = False
    if marker.exists():
        try:
            last = pd.Timestamp(marker.read_text().strip())
            fresh = (now - last).total_seconds() < 24 * 60 * 60
        except Exception:
            fresh = False
    cbbdata_key = os.environ.get("CBD_API_KEY") or st.secrets.get("CBD_API_KEY", "")
    cbbdata_cache_exists = (RAW_DIR / "cbbdata_torvik_archive.parquet").exists()
    # If a key is added after the last daily sync, do not wait another day
    # before creating the first CBBData cache.
    if fresh and (not cbbdata_key or cbbdata_cache_exists):
        return

    errors = []
    with st.status("Automatically syncing CBB data sources...", expanded=False) as sync:
        sync.write("Updating ESPN team boxes and schedules (2022 onward)...")
        try:
            downloaded, missing = download_seasons(start_year=2022, end_year=current_year)
            sync.write(f"Historical ESPN sync complete: {len(downloaded)} new files.")
            if missing:
                sync.write(f"Some older release assets are unavailable: {len(missing)}.")
        except Exception as exc:
            errors.append(f"Historical ESPN: {type(exc).__name__}: {exc}")

        sync.write(f"Refreshing live ESPN data for season {current_year}...")
        try:
            live_files = download_current_espn_season(current_year)
            sync.write("Live ESPN data refreshed: " + ", ".join(live_files))
        except Exception as exc:
            errors.append(f"Current ESPN: {type(exc).__name__}: {exc}")

        sync.write("Refreshing Torvik daily ratings and historical snapshots...")
        try:
            torvik_files, torvik_missing = download_torvik_archives(
                start_year=2022, end_year=current_year
            )
            sync.write(f"Torvik daily archive refreshed: {len(torvik_files)} files.")
            if torvik_missing:
                errors.append("Torvik archive gaps: " + "; ".join(torvik_missing[:5]))
        except Exception as exc:
            errors.append(f"Torvik archive: {type(exc).__name__}: {exc}")

        sync.write("Refreshing the CBBData historical Torvik archive...")
        try:
            cbbdata_frame, cbbdata_message = download_cbbdata_torvik_archive(
                api_key=cbbdata_key or None
            )
            sync.write(cbbdata_message)
        except Exception as exc:
            errors.append(f"CBBData archive: {type(exc).__name__}: {exc}")

        sync.write(f"Refreshing current-season Torvik team ratings for {current_year}...")
        try:
            ratings = download_current_torvik_ratings(current_year)
            sync.write(f"Current Torvik ratings loaded for {len(ratings)} teams.")
        except Exception as exc:
            errors.append(f"Current Torvik ratings: {type(exc).__name__}: {exc}")

        marker_time = now - pd.Timedelta(hours=23) if errors else now
        marker.write_text(marker_time.isoformat())
        st.cache_data.clear()
        st.cache_resource.clear()
        if errors:
            sync.update(label="Data sync finished with source warnings", state="error")
            for error in errors:
                st.warning(error)
            st.info("The dashboard will continue using previously cached data where available and retry the sync in about one hour.")
        else:
            sync.update(label="All CBB data sources synchronized", state="complete")
@st.cache_resource(show_spinner=False)
def cached_team_games():
    return load_team_games()

@st.cache_resource(show_spinner=False)
def cached_schedules():
    return load_schedules()

@st.cache_resource(show_spinner=False)
def cached_standings():
    return load_standings()

@st.cache_resource(show_spinner=False)
def cached_future_schedule():
    return load_schedule_games()

@st.cache_resource(show_spinner=False)
def cached_torvik_archive():
    return load_torvik_archive()

@st.cache_resource(show_spinner=False)
def cached_current_torvik(year):
    return load_current_torvik_ratings(year)

@st.cache_resource(show_spinner=False)
def cached_torvik_game_stats():
    return load_torvik_game_stats()

if os.environ.get('CBB_QUANT_DISABLE_AUTO_SYNC') != '1':
    auto_sync_data()
with st.status("Preparing the dashboard...", expanded=True) as startup:
    try:
        startup.write("1/4 Reading team box-score files...")
        raw, team_errors = cached_team_games()
        startup.write(f"Loaded {len(raw):,} team-game rows.")
        startup.write("2/4 Reading schedule and venue metadata...")
        schedules, schedule_errors = cached_schedules()
        startup.write(f"Loaded {len(schedules):,} schedule records.")
        startup.write("3/4 Reading standings and future schedules...")
        standings, standing_errors = cached_standings()
        future_schedule, future_errors = cached_future_schedule()
        try:
            torvik_archive = cached_torvik_archive()
            torvik_archive_refresh_error = None
        except Exception as torvik_exc:
            # A Torvik source outage must never prevent the ESPN dashboard
            # from loading. Use the last locally cached archive if available.
            torvik_archive = load_torvik_archive()
            torvik_archive_refresh_error = f"{type(torvik_exc).__name__}: {torvik_exc}"
        torvik_game_stats = cached_torvik_game_stats()
        startup.write("4/4 Preparing model features and validating data...")
        conference_standings = prepare_conference_standings(standings)
        if not conference_standings.empty and "season" in conference_standings:
            conference_standings = conference_standings[conference_standings.season == conference_standings.season.max()]
        games = prepare_games(raw, schedules)
        # Release the full raw frame immediately; downstream views use the prepared frame.
        del raw
        errors = team_errors + schedule_errors + standing_errors + future_errors
        startup.update(label="Dashboard data loaded.", state="complete", expanded=False)
    except Exception as exc:
        startup.update(label="Dashboard startup failed.", state="error", expanded=True)
        st.error(f"Startup error: {type(exc).__name__}: {exc}")
        st.exception(exc)
        st.stop()
if errors:
    with st.expander("Data warnings"):
        for item in errors: st.write(item)
if games.empty:
    st.warning("No team box-score data found yet. Automatic data sync will retry on the next app refresh.")
    st.markdown("Source: [SportsDataverse / hoopR](https://github.com/sportsdataverse/hoopR-mbb-data).")
    st.stop()
required={"date","team","opponent","points","opp_points","poss_est"}
missing=required-set(games.columns)
if missing:
    st.error("Missing model fields: "+", ".join(sorted(missing))); st.write(list(games.columns)); st.stop()
games=games.dropna(subset=list(required)); games=games[games.poss_est.between(45,90)]
if games.empty: st.error("No usable rows after validation."); st.stop()
latest=games.date.max(); teams=sorted(games.team.astype(str).unique())
current_clock=pd.Timestamp.now('UTC')
current_season_year=int(current_clock.year + (current_clock.month >= 7))
current_torvik=cached_current_torvik(current_season_year)
n_games=games.game_id.nunique() if "game_id" in games else 0
st.caption(f"{len(games):,} team-game rows | {n_games:,} games | {len(teams)} teams | through {latest:%Y-%m-%d}")
pred_tab,ratings_tab,backtest_tab,ev_tab,health_tab,method_tab=st.tabs(["Game Predictor","Team Ratings","Backtesting","Moneyline EV","Data Health","Methodology"])
with pred_tab:
    st.subheader("Pregame matchup projection")
    c1,c2,c3=st.columns(3)
    away=c1.selectbox("Away team",teams,0); home=c2.selectbox("Home team",teams,min(1,len(teams)-1))
    game_date=c3.date_input("Game date",latest.date()+pd.Timedelta(days=1))
    neutral=st.checkbox("Neutral-site game",False)
    use_torvik_blend=st.checkbox("Include archived Torvik ratings (experimental, 25%)",False,
        help="Uses the latest dated Torvik snapshot strictly before the selected game date. Disabled by default until the chronological comparison validates it.")
    ratings=ratings_as_of(games,pd.Timestamp(game_date))
    torvik_prediction_snapshot=torvik_ratings_as_of(torvik_archive,pd.Timestamp(game_date)) if not torvik_archive.empty else pd.DataFrame()
    estimated_hca=estimate_home_court_points(games,pd.Timestamp(game_date),home_team=home)
    torvik_hca_estimates = estimate_torvik_hca(torvik_game_stats, pd.Timestamp(game_date), [home]) if not torvik_game_stats.empty else {}
    torvik_hca = torvik_hca_estimates.get(str(home))
    hca_method = st.selectbox(
        "Home-court estimation method",
        ["CBB Quant historical split", "Torvik opponent-adjusted (experimental)", "Average of both (experimental)"],
        index=0,
        help="Torvik and blended options are experimental. Keep the default until paired chronological testing establishes whether they improve accuracy."
    )
    if hca_method == "Torvik opponent-adjusted (experimental)" and torvik_hca is not None:
        selected_hca = float(torvik_hca)
    elif hca_method == "Average of both (experimental)" and torvik_hca is not None:
        selected_hca = (float(estimated_hca) + float(torvik_hca)) / 2.0
    else:
        selected_hca = float(estimated_hca)
    try:
        f=predict_matchup(ratings,away,home,neutral=neutral,home_court_points=selected_hca,
            torvik_ratings=torvik_prediction_snapshot if use_torvik_blend else None,torvik_weight=0.25)
        a,b,c,d=st.columns(4)
        a.metric(f"{away} projected",f"{f['away_points']:.1f}"); b.metric(f"{home} projected",f"{f['home_points']:.1f}")
        c.metric("Projected total",f"{f['total']:.1f}"); d.metric(f"{home} win probability",f"{f['home_win_prob']:.1%}")
        st.write(f"Projected spread: **{home} {f['home_spread']:+.1f}**")
        if f["torvik_model_used"]:
            st.caption(f"Torvik blend active: 25% weight | snapshot {torvik_prediction_snapshot.torvik_snapshot_date.iloc[0].date()} | both teams matched.")
        elif use_torvik_blend:
            st.caption("Torvik blend selected, but both teams did not match the dated snapshot; ESPN-only projection shown.")
        else:
            st.caption("ESPN-only projection. Enable the experimental Torvik blend to compare.")
        st.caption(f"Projected pace {f['possessions']:.1f} | Selected HCA: {selected_hca:.2f} points ({hca_method}) | Internal estimate: {estimated_hca:.2f} | Pregame sample: {f['away_games']} and {f['home_games']} games.")
        if torvik_hca is not None:
            st.info(f"Independent Torvik opponent-adjusted HCA research estimate for {home}: {torvik_hca:.2f} points. Available as an experimental projection option; it is not the default pending validation.")
        else:
            st.caption("Independent Torvik game-log HCA comparison is unavailable from the public feed. The primary HCA estimate uses the automatically refreshed ESPN game history.")
        st.warning("Win probabilities are provisional and uncalibrated. Do not treat them as fair prices or betting edges.")
    except Exception as exc: st.error(str(exc))
with ratings_tab:
    st.subheader("Opponent-adjusted team ratings")
    through=st.date_input("Use games before this date",latest.date()+pd.Timedelta(days=1),key="rating_date")
    r=ratings_as_of(games,pd.Timestamp(through))
    torvik_snapshot=torvik_ratings_as_of(torvik_archive,pd.Timestamp(through)) if not torvik_archive.empty else pd.DataFrame()
    if not current_torvik.empty:
        st.subheader(f"Current {current_season_year} Bart Torvik T-Rank")
        st.caption("Current-season T-Rank benchmark from the automatically refreshed public feed. It is not a historical pregame snapshot and is excluded from historical backtests.")
        if "as_of_date" in current_torvik.columns:
            latest_torvik_fetch = pd.to_datetime(current_torvik["as_of_date"], errors="coerce").max()
            if pd.notna(latest_torvik_fetch):
                st.caption(f"Mirror's ratings data-through date: {latest_torvik_fetch:%Y-%m-%d}.")
        rank_col = "rank" if "rank" in current_torvik.columns else "barthag"
        st.dataframe(current_torvik.sort_values(rank_col, ascending=(rank_col == "rank")).copy(), width='stretch', hide_index=True)
    if not torvik_snapshot.empty:
        st.subheader("Free external benchmark: Bart Torvik T-Rank archive")
        st.caption(f"Latest archived snapshot strictly before {through}: {torvik_snapshot.torvik_snapshot_date.iloc[0].date()}. The archived snapshot can feed the optional 25% Torvik blend in game predictions when both teams match the crosswalk; current-season undated ratings are never used for historical forecasts.")
        st.dataframe(torvik_snapshot.sort_values("torvik_rank", ascending=True).copy() if "torvik_rank" in torvik_snapshot else torvik_snapshot.sort_values("torvik_adj_o", ascending=False).copy(), width='stretch', hide_index=True)
    else:
        st.info("No local Torvik archive found for this date yet. The automatic daily sync is responsible for loading the date-stamped T-Rank history.")
    if r.empty: st.info("No games available before that cutoff.")
    else:
        view=r.sort_values("off_adj",ascending=False).copy()
        d1_teams=conference_standings.team_display_name.astype(str).tolist() if not conference_standings.empty and "team_display_name" in conference_standings else None
        wab=estimate_wab(games,r,pd.Timestamp(through),d1_teams=d1_teams)
        projected_wab=project_end_season_wab(games,future_schedule,r,pd.Timestamp(through),d1_teams=d1_teams)
        if not wab.empty:
            st.subheader("Résumé context: estimated WAB")
            st.caption("CBB Quant estimate using its own 45th-ranked power rating as the bubble proxy. This is not official NCAA NET-based WAB. [Official NCAA WAB rankings](https://www.ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-wab-ranking).")
            st.dataframe(wab.round(2),width='stretch',hide_index=True)
            if not projected_wab.empty:
                st.subheader("Projected end-of-season WAB")
                st.caption("Current actual results plus projected results over the remaining scheduled games; highly sensitive to team-strength and win-probability calibration.")
                st.dataframe(projected_wab.round(2),width='stretch',hide_index=True)
        conf_power,team_conf=conference_power_ratings(r,conference_standings)
        if not conf_power.empty:
            st.subheader("Conference power rankings")
            st.caption("Ranked by average opponent-adjusted net rating of mapped teams; not a résumé ranking.")
            st.dataframe(conf_power.round(2),width='stretch',hide_index=True)
            st.subheader("Team rankings within conferences")
            st.dataframe(team_conf[["conference","conference_team_rank","team","net_rating","off_adj","def_adj"]].round(2),width='stretch',hide_index=True)
        if not conference_standings.empty:
            st.subheader("ESPN conference standings")
            st.dataframe(conference_standings,width='stretch',hide_index=True)
        for col in ["efg_pct","tov_pct","ft_rate"]:
            view[col]=view[col]*100
        view=view.rename(columns={"efg_pct":"eFG %","tov_pct":"TOV %","ft_rate":"FTA/FGA %"})
        st.dataframe(view.round(1),width='stretch',hide_index=True)
        st.caption("Higher adjusted offense is better; lower adjusted defense is better. Four-factor columns remain descriptive only and are disabled in the default projection.")
with backtest_tab:
    st.subheader("Chronological out-of-sample evaluation")
    st.write("Every forecast uses only earlier dates; all games on a given date are held out together.")
    maximum=st.slider("Most recent games to evaluate",100,2000,1500,100)
    minimum=st.slider("Minimum prior team games",1,10,3)
    st.download_button("Download closing-lines CSV template",
        "date,home,away,home_spread,total,home_moneyline,away_moneyline,provider\\n2026-12-01,Home Team,Away Team,-3.5,145.5,-150,130,Example Book\\n",
        "cbb_closing_lines_template.csv","text/csv")
    market_file=st.file_uploader("Optional: upload historical closing-lines CSV",type=["csv"],key="closing_lines")
    if st.button("Run walk-forward backtest",type="primary"):
        with st.spinner("Running evaluation..."):
            try:
                forecasts,metrics=walk_forward_backtest(games,min_team_games=minimum,max_games=maximum,torvik_archive=torvik_archive)
                if forecasts.empty: st.warning(metrics.get("error","No forecasts generated."))
                else:
                    a,b,c,d=st.columns(4)
                    spread_delta=f"{metrics['spread_mae_improvement_pct']:+.1f}% vs baseline" if metrics["spread_mae_improvement_pct"] is not None else None
                    total_delta=f"{metrics['total_mae_improvement_pct']:+.1f}% vs baseline" if metrics["total_mae_improvement_pct"] is not None else None
                    a.metric("Evaluated games",f"{metrics['games']:,}"); b.metric("Spread MAE",f"{metrics['spread_mae']:.2f}",delta=spread_delta)
                    c.metric("Total MAE",f"{metrics['total_mae']:.2f}",delta=total_delta); d.metric("Raw win Brier",f"{metrics['home_win_brier']:.4f}")
                    e,f=st.columns(2)
                    e.metric("Rolling calibrated spread MAE",f"{metrics['calibrated_spread_mae']:.2f}")
                    f.metric("Rolling calibrated win Brier",f"{metrics['calibrated_home_win_brier']:.4f}")
                    hca_comparison=metrics.get("home_court_comparison",{})
                    g,h=st.columns(2)
                    g.metric("Selected HCA spread MAE",f"{hca_comparison.get('walk_forward_selected_hca_spread_mae',metrics['spread_mae']):.2f}")
                    raw_hca_mae=hca_comparison.get("raw_historical_split_spread_mae")
                    hca_delta=hca_comparison.get("spread_mae_improvement_pct_vs_raw_split")
                    h.metric("Raw-split HCA spread MAE",f"{raw_hca_mae:.2f}" if raw_hca_mae is not None else "N/A",
                             delta=f"{hca_delta:+.1f}% selected vs raw" if hca_delta is not None else None)
                    st.caption("The HCA comparison uses identical held-out games and neutral-court predictions, changing only the home-court estimate. The selected method uses opponent-adjusted residual HCA after its warm-up period; raw historical home/away splits are shown as the benchmark. Overall baselines: team-specific estimated HCA only (0 on neutral sites) for margin, and twice the historical average team score before each game date for total. Rolling calibration uses completed earlier dates only; win probabilities remain provisional until independently calibrated.")
                    st.json(metrics); st.dataframe(forecasts.tail(100),width='stretch',hide_index=True)
                    st.download_button("Download predictions CSV",forecasts.to_csv(index=False),"cbb_walk_forward_predictions.csv","text/csv")
                    if not torvik_archive.empty:
                        st.subheader("Independent Bart Torvik historical benchmark")
                        with st.spinner("Evaluating archived Torvik ratings using pregame snapshots..."):
                            torvik_forecasts, torvik_metrics = evaluate_torvik_backtest(games, torvik_archive, max_games=maximum)
                        st.json(torvik_metrics)
                        if not torvik_forecasts.empty:
                            st.dataframe(torvik_forecasts.tail(50), width='stretch', hide_index=True)
                            st.download_button("Download Torvik benchmark CSV", torvik_forecasts.to_csv(index=False),
                                               "torvik_historical_benchmark.csv", "text/csv")
                        else:
                            st.warning(torvik_metrics.get("error", "No Torvik forecasts could be matched."))
                    else:
                        st.info("The independent Torvik backtest will become available automatically once the daily ratings archive has synchronized.")
                    if market_file is not None:
                        try:
                            market_rows=pd.read_csv(market_file)
                            matched,market_metrics=compare_to_closing_market(forecasts,market_rows)
                            st.subheader("Closing-market benchmark")
                            st.caption("Market lines are medianed across uploaded providers. home_spread must be the home team's handicap (home favorite = negative).")
                            st.json(market_metrics)
                            st.dataframe(matched[["date","home","away","pred_margin","home_spread","pred_total","total","home_win_prob","calibrated_home_win_prob","market_home_win_prob"]].tail(100),width='stretch',hide_index=True)
                        except Exception as market_exc:
                            st.error(f"Closing-market comparison failed: {market_exc}")
                    if not torvik_game_stats.empty:
                        st.subheader("Paired home-court method comparison")
                        st.caption("Same CBB Quant neutral-court predictions and same held-out games; only the HCA estimator changes. Both methods use prior dates only.")
                        with st.spinner("Comparing internal HCA with Torvik opponent-adjusted HCA..."):
                            hca_forecasts, hca_metrics = compare_hca_backtest(
                                games, torvik_game_stats, max_games=maximum, min_team_games=minimum
                            )
                        if hca_forecasts.empty:
                            st.warning(hca_metrics.get("error", "No HCA comparison forecasts."))
                        else:
                            st.json(hca_metrics)
                            st.dataframe(hca_forecasts.tail(100), width='stretch', hide_index=True)
                            st.download_button("Download paired HCA comparison CSV",
                                hca_forecasts.to_csv(index=False), "cbb_hca_method_comparison.csv", "text/csv")
                    else:
                        st.info("The separate Torvik game-log comparison is not available from the public mirror; the ESPN-based HCA backtest remains available.")
                    st.info("These are forecast diagnostics, not betting ROI or evidence of an edge.")
            except Exception as exc: st.error(f"Backtest failed: {exc}")
with ev_tab:
    st.subheader("Moneyline expected-value calculator")
    st.caption("Manual arithmetic only; no sportsbook feed and no probability validation.")
    a,b,c=st.columns(3)
    prob=a.number_input("Estimated win probability (%)",0.0,100.0,55.0,.5)
    odds=b.number_input("American odds",-10000,10000,-110,5)
    stake=c.number_input("Stake ($)",1.0,100000.0,100.0,10.0)
    if odds:
        result=moneyline_ev(prob/100,odds,stake)
        x,y,z=st.columns(3)
        x.metric("Expected net profit",f"${result['ev']:.2f}"); y.metric("Expected ROI",f"{result['roi']:.2%}")
        z.metric("Break-even probability",f"{result['break_even_probability']:.2%}")
        st.caption(f"One-sided implied probability: {implied_probability(odds):.2%}; this is not a no-vig market probability.")
    else: st.error("American odds cannot be zero.")
with health_tab:
    st.subheader("Source data diagnostics")
    st.metric("Cached Torvik archive rows", f"{len(torvik_archive):,}")
    st.metric("Current-season Torvik teams cached", f"{len(current_torvik):,}")
    st.metric("Torvik game-log team rows cached", f"{len(torvik_game_stats):,}")
    if not torvik_archive.empty:
        st.caption(f"Torvik snapshot coverage: {torvik_archive.date.min().date()} through {torvik_archive.date.max().date()} | {torvik_archive.team.nunique()} distinct team labels.")
    st.caption("Venue pairing audit is calculated on demand so it does not delay the Game Predictor during startup.")
    if st.button("Run venue and pairing audit", type="primary"):
        with st.spinner("Pairing historical games and checking venue metadata..."):
            try:
                paired_games, venue_audit = build_game_table(games, return_audit=True)
                st.session_state["cbb_venue_audit"] = venue_audit
                st.session_state["cbb_paired_games"] = paired_games
            except Exception as exc:
                st.error(f"Venue audit failed: {type(exc).__name__}: {exc}")
    venue_audit = st.session_state.get("cbb_venue_audit")
    paired_games = st.session_state.get("cbb_paired_games", pd.DataFrame())
    if venue_audit is None:
        st.info("The venue audit has not been run yet. The Game Predictor is available without it.")
    else:
        a,b,c,d=st.columns(4)
        a.metric("Team-game rows",f"{len(games):,}"); b.metric("Teams",f"{games.team.nunique():,}")
        c.metric("Paired games",f"{venue_audit['paired_games']:,}")
        known=venue_audit["neutral_site_games"]+venue_audit["non_neutral_games"]
        d.metric("Known venue flags",f"{known/venue_audit['paired_games']:.1%}" if venue_audit["paired_games"] else "0%")
        x,y,z=st.columns(3)
        x.metric("Neutral-site games",f"{venue_audit['neutral_site_games']:,}")
        y.metric("True home-court games",f"{venue_audit['non_neutral_games']:,}")
        z.metric("Missing venue flags",f"{venue_audit['missing_venue_flag_games']:,}")
        st.caption("Neutral-site games are forecast with zero home-court advantage and are calibrated separately from true home games. Games with unknown venue are excluded rather than incorrectly treated as home games.")
        if not paired_games.empty:
            monthly=paired_games.assign(month=paired_games.date.dt.to_period("M").astype(str)).groupby(["month","neutral"]).size().unstack(fill_value=0)
            monthly=monthly.rename(columns={False:"Non-neutral home games",True:"Neutral-site games"})
            st.subheader("Venue mix by month")
            st.dataframe(monthly,width='stretch')
        if "source_file" in games:
            st.dataframe(games.groupby("source_file").agg(rows=("team","size"),teams=("team","nunique"),first_game=("date","min"),last_game=("date","max")).reset_index(),width='stretch',hide_index=True)
        st.write("Raw source columns"); st.code(", ".join(map(str,raw.columns)))
        st.write("Missingness (%)"); st.dataframe(games[list(required)].isna().mean().mul(100).round(2).to_frame("Missing %"))
with method_tab:
    st.markdown("""
### Current model
- Possessions: FGA − offensive rebounds + turnovers + 0.475 × FTA.
- Opponent-adjusted offensive and defensive efficiency, iterated across the schedule.
- Exponential recency weighting and shrinkage toward league average for low samples.
- Projected pace from each team's weighted pace; projected scoring from offense versus opponent defense.
- Recency-weighted four-factor rates are descriptive diagnostics only; the four-factor regression layer is disabled by default after underperforming in paired backtests.
- Home-court advantage uses each team's home-versus-away margin split, a 180-day recency half-life, and effective-sample-size shrinkage toward a league estimate and 3-point prior. Only strictly prior non-neutral games are eligible.
- WAB is a clearly labeled CBB Quant proxy using its 45th-ranked power rating, not official NCAA NET-based WAB.
- Bart Torvik T-Rank current ratings are available without an API key. Date-stamped archive files are available in the public toRvik-data repository for 2015-2023; the latest archived snapshot strictly before the selected date is displayed separately. Current-season ratings are displayed as a live benchmark only and are never used in historical backtests.
- Torvik is a free KenPom-style independent rating source, not KenPom data. The optional game-log download derives a separate opponent-adjusted home-court estimate from pregame AdjOE/AdjDE and actual game efficiency; it is shown beside the internal estimate for research only and is not blended into predictions until chronological validation is complete. Its ratings are not yet blended into score projections pending team-name matching and chronological out-of-sample ensemble validation.
- No KenPom ratings are currently ingested. Free public KenPom-labelled datasets located so far are end-of-season snapshots or require a KenPom subscription; they do not provide a verified, authorized daily pregame feed suitable for leak-free game-level backtesting.
- Conference power ranks aggregate the mean adjusted net rating of teams mapped to each ESPN conference.
- Schedule files supply neutral-site flags; home-court points are not applied to neutral games.

### Limitations
- Transparent baseline, not a trained ensemble or validated betting model.
- The predictor's default fixed-standard-deviation win probability remains provisional. Backtests separately test a rolling residual calibrator trained only on completed earlier dates.
- No player availability, injuries, roster continuity, rest/travel, market odds, closing-line value, or ROI analysis.
- EV arithmetic depends entirely on the probability entered.
""")
st.caption("Data: SportsDataverse / hoopR ESPN men's college basketball team box scores and schedules. Check source terms and attribution before redistribution.")
