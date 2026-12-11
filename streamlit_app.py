import pandas as pd
import streamlit as st
from src.data import load_team_games,prepare_games,download_seasons
from src.model import ratings_as_of,predict_matchup
st.set_page_config(page_title='CBB Quant',page_icon='🏀',layout='wide')
st.title('🏀 CBB Quant');st.caption('College basketball projections, team ratings, and betting research')
with st.sidebar:
 st.header('Model controls');neutral=st.checkbox('Neutral-site game',False);st.caption('Place source Parquet files in data/raw/. Raw data is not committed to Git.')
with st.expander('Get historical data',expanded=True):
 start_year=st.selectbox('First season file to download',list(range(2003,2027)),index=12,format_func=lambda y:f'{y} file')
 if st.button('Download / update public data',type='primary'):
  with st.spinner('Downloading public season files from SportsDataverse...'):
   try:
    downloaded,missing_years=download_seasons(start_year=start_year)
    st.success(f'Downloaded {len(downloaded)} new files. Existing files were kept.')
    if missing_years:st.warning('No release assets found for: '+', '.join(map(str,missing_years)))
    st.rerun()
   except Exception as exc:st.error(f'Download failed: {exc}')
raw,errors=load_team_games();games=prepare_games(raw)
if games.empty:
 st.warning('No team-game data found. No predictions are being generated.')
 st.markdown('Download team box-score Parquet files from the [SportsDataverse releases](https://github.com/sportsdataverse/sportsdataverse-data/releases), then place them in data/raw/. Include multiple completed seasons plus the current season to date.')
 st.info('No fabricated ratings, odds, or model performance claims are shown.');st.stop()
if errors:
 with st.expander('Data loading warnings'):
  for e in errors:st.write(e)
required={'date','team','opponent','points','opp_points','poss_est'};missing=required-set(games.columns)
if missing:st.error('Missing fields: '+', '.join(sorted(missing)));st.write(list(games.columns));st.stop()
games=games.dropna(subset=list(required));games=games[games.poss_est.between(40,100)]
if games.empty:st.error('No usable team-game rows after validation.');st.stop()
latest=games.date.max();teams=sorted(games.team.astype(str).unique());st.caption(f'{len(games):,} team-game rows | {games.game_id.nunique() if "game_id" in games else "unknown"} unique games | latest data {latest:%Y-%m-%d}')
t1,t2,t3,t4=st.tabs(['Game Predictor','Team Ratings','Data Health','Methodology'])
with t1:
 st.subheader('Matchup forecast');c1,c2,c3=st.columns(3);away=c1.selectbox('Away team',teams,0);home=c2.selectbox('Home team',teams,min(1,len(teams)-1));as_of=c3.date_input('Prediction date',latest.date()+pd.Timedelta(days=1))
 try:
  r=ratings_as_of(games,pd.Timestamp(as_of)+pd.Timedelta(days=1));f=predict_matchup(r,away,home,neutral);a,b,c,d=st.columns(4)
  a.metric(away,f'{f["away_points"]:.1f}');b.metric(home,f'{f["home_points"]:.1f}');c.metric('Projected total',f'{f["total"]:.1f}');d.metric('Home win probability',f'{f["home_win_prob"]:.1%}')
  st.write(f'Projected spread: **{home} {f["home_spread"]:+.1f}**');st.caption(f'Rating samples: {f["away_games"]} and {f["home_games"]} team games.');st.warning('Win probability is a provisional uncalibrated estimate, not a verified fair price or betting edge.')
 except Exception as e:st.error(str(e))
with t2:
 st.subheader('Opponent-adjusted team ratings');date=st.date_input('Ratings through date (exclusive)',latest.date(),key='rating_date');r=ratings_as_of(games,pd.Timestamp(date))
 if not r.empty:st.dataframe(r.sort_values('off_adj',ascending=False),use_container_width=True,hide_index=True)
 st.caption('Lower adjusted defensive efficiency is better. This is an early baseline, not a validated rating.')
with t3:
 a,b,c=st.columns(3);a.metric('Team-game rows',f'{len(games):,}');b.metric('Teams',f'{games.team.nunique():,}');c.metric('Date range',f'{games.date.min():%Y-%m-%d} to {latest:%Y-%m-%d}')
 if 'source_file' in games:st.dataframe(games.groupby('source_file').agg(rows=('team','size'),teams=('team','nunique'),first_game=('date','min'),last_game=('date','max')).reset_index(),use_container_width=True,hide_index=True)
 st.write('Detected columns');st.code(', '.join(map(str,raw.columns)));st.write('Missingness (%)');st.dataframe(games.isna().mean().mul(100).round(1).to_frame('Missing %'))
with t4:
 st.markdown('''### Baseline methodology
- Possessions estimated as FGA minus offensive rebounds plus turnovers plus 0.475 times FTA.
- Offensive and defensive efficiencies adjusted iteratively for opponent strength.
- Matchup pace is the average of each team's observed pace.
- Projected points equal pace multiplied by matchup efficiency.
- A provisional 3-point home-court adjustment is applied unless neutral site is selected.
- Win probability uses a fixed 11.5-point margin standard deviation and is **not calibrated**.

### Not implemented yet
Chronological walk-forward backtesting, roster and injury adjustments, preseason priors, market odds ingestion, push-aware distributions, probability calibration, and automated data refresh. These are required before EV recommendations can be trusted.''')
