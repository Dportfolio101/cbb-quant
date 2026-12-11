from pathlib import Path
import re
import requests
import pandas as pd
import numpy as np
RAW_DIR=Path('data/raw')
RELEASE_API='https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_mens_college_basketball_team_boxscores'
ALIASES={'game_id':['game_id','event_id','id'],'date':['game_date','date','event_date','start_date'],'team':['team_display_name','team_name','team','school','team_short_display_name'],'opponent':['opponent_display_name','opponent_name','opponent','opp_team'],'home_away':['home_away','home_away_flag','location','team_home_away'],'points':['team_score','points','score','team_points'],'opp_points':['opponent_team_score','opponent_score','opp_score','opp_points'],'fga':['field_goals_attempted','field_goal_attempts','fga'],'fta':['free_throws_attempted','free_throw_attempts','fta'],'orb':['offensive_rebounds','offensive_rebound','orb'],'tov':['turnovers','total_turnovers','tov']}
def norm(s):return re.sub(r'[^a-z0-9]+','_',str(s).strip().lower()).strip('_')
def normalize_columns(df):
 out=df.copy();lookup={norm(c):c for c in out.columns};rename={}
 for target,candidates in ALIASES.items():
  for c in candidates:
   if norm(c) in lookup:rename[lookup[norm(c)]]=target;break
 out=out.rename(columns=rename)
 if 'date' in out:out['date']=pd.to_datetime(out.date,errors='coerce',utc=True).dt.tz_convert(None)
 for c in ['points','opp_points','fga','fta','orb','tov']:
  if c in out:out[c]=pd.to_numeric(out[c],errors='coerce')
 if 'home_away' in out:out['home_away']=out.home_away.astype(str).str.lower()
 return out
def download_seasons(start_year=2015,end_year=None,data_dir=RAW_DIR):
 end_year=end_year or pd.Timestamp.utcnow().year+1;dest=Path(data_dir);dest.mkdir(parents=True,exist_ok=True)
 response=requests.get(RELEASE_API,timeout=30);response.raise_for_status();release=response.json();asset_response=requests.get(release['assets_url']+'?per_page=100&page=1',timeout=30);asset_response.raise_for_status();assets=asset_response.json()
 by_year={}
 for asset in assets:
  m=re.fullmatch(r'team_box_([0-9]{4})[.]parquet',asset.get('name',''))
  if m:by_year[int(m.group(1))]=asset['browser_download_url']
 downloaded=[];missing=[]
 for year in range(start_year,end_year+1):
  name=f'team_box_{year}.parquet';path=dest/name
  if path.exists() and path.stat().st_size>0:continue
  url=by_year.get(year)
  if not url:missing.append(year);continue
  r=requests.get(url,timeout=120);r.raise_for_status();path.write_bytes(r.content);downloaded.append(name)
 return downloaded,missing
def load_team_games(data_dir=RAW_DIR):
 frames=[];errors=[]
 for f in sorted(Path(data_dir).glob('*.parquet')):
  try:d=normalize_columns(pd.read_parquet(f));d['source_file']=f.name;frames.append(d)
  except Exception as e:errors.append(f'{f.name}: {e}')
 if not frames:return pd.DataFrame(),errors
 data=pd.concat(frames,ignore_index=True,sort=False)
 if {'game_id','team'}.issubset(data.columns):data=data.drop_duplicates(['game_id','team'],keep='last')
 return data,errors
def prepare_games(df):
 if df.empty:return df
 d=df.copy();need={'fga','fta','orb','tov'}
 d['poss_est']=d.fga-d.orb.fillna(0)+d.tov.fillna(0)+0.475*d.fta.fillna(0) if need.issubset(d.columns) else np.nan
 if 'home_away' in d:
  ha=d.home_away.astype(str);d['is_home']=ha.str.contains('home|^h$',case=False,regex=True);d['is_away']=ha.str.contains('away|^a$',case=False,regex=True);d['is_neutral']=~(d.is_home|d.is_away)
 else:d['is_home']=False;d['is_away']=False;d['is_neutral']=True
 return d
