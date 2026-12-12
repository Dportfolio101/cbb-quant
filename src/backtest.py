"""Chronological game-level backtesting with pregame-only ratings."""
import numpy as np
import pandas as pd
from .model import ratings_as_of,predict_matchup

def build_game_table(team_games):
    required={"game_id","date","team","opponent","points","opp_points","poss_est","is_home","is_away"}
    missing=required-set(team_games.columns)
    if missing: raise ValueError("Backtest requires: "+", ".join(sorted(missing)))
    rows=[]
    data=team_games.dropna(subset=["game_id","date","team","opponent","points","opp_points","poss_est"])
    for game_id,g in data.groupby("game_id",sort=False):
        h,a=g[g.is_home],g[g.is_away]
        if len(h)!=1 or len(a)!=1: continue
        h,a=h.iloc[0],a.iloc[0]
        if str(h.team)!=str(a.opponent) or str(a.team)!=str(h.opponent):
            if "team_id" not in g or "opponent_id" not in g: continue
            if h.team_id!=a.opponent_id or a.team_id!=h.opponent_id: continue
        neutral=h.get("neutral_site",pd.NA)
        if pd.isna(neutral): continue
        rows.append({"game_id":game_id,"date":pd.Timestamp(min(h.date,a.date)).normalize(),"home":str(h.team),"away":str(a.team),
                     "home_points":float(h.points),"away_points":float(a.points),"neutral":bool(neutral)})
    return pd.DataFrame(rows).sort_values(["date","game_id"]).reset_index(drop=True) if rows else pd.DataFrame()

def walk_forward_backtest(team_games,min_team_games=3,max_games=1500):
    table=build_game_table(team_games)
    if table.empty: return pd.DataFrame(),{"error":"No paired games with schedule neutral-site metadata. Download schedule files too."}
    if max_games: table=table.tail(int(max_games)).copy()
    forecasts=[]
    date_groups=list(table.groupby("date",sort=True))
    for date_index,(date,slate) in enumerate(date_groups,1):
        if date_index==1 or date_index%10==0 or date_index==len(date_groups):
            print(f"Backtest progress: {date_index}/{len(date_groups)} dates; {len(forecasts)} forecasts",flush=True)
        ratings=ratings_as_of(team_games,date)
        if ratings.empty: continue
        eligible=set(ratings.loc[ratings.games>=min_team_games,"team"])
        history=team_games.loc[team_games.date<date]
        baseline_total=float(2*history.points.mean()) if not history.empty else np.nan
        for game in slate.itertuples(index=False):
            if game.home not in eligible or game.away not in eligible: continue
            try: pred=predict_matchup(ratings,game.away,game.home,neutral=game.neutral)
            except (ValueError,KeyError): continue
            margin=game.home_points-game.away_points; total=game.home_points+game.away_points
            baseline_margin=0.0 if game.neutral else 3.0
            forecasts.append({"game_id":game.game_id,"date":date,"home":game.home,"away":game.away,"neutral":game.neutral,
              "actual_home":game.home_points,"actual_away":game.away_points,"pred_home":pred["home_points"],"pred_away":pred["away_points"],
              "pred_margin":pred["home_margin"],"actual_margin":margin,"pred_total":pred["total"],"actual_total":total,
              "baseline_margin":baseline_margin,"baseline_total":baseline_total,
              "home_win_prob":pred["home_win_prob"],"home_win":int(margin>0),"margin_error":pred["home_margin"]-margin,
              "total_error":pred["total"]-total,"baseline_margin_error":baseline_margin-margin,
              "baseline_total_error":baseline_total-total})
    result=pd.DataFrame(forecasts)
    if result.empty: return result,{"error":"No games met the minimum pregame sample requirement."}
    me=result.margin_error.to_numpy(); te=result.total_error.to_numpy()
    bme=result.baseline_margin_error.to_numpy(); bte=result.baseline_total_error.to_numpy()
    p=result.home_win_prob.clip(1e-6,1-1e-6).to_numpy(); y=result.home_win.to_numpy()
    spread_mae=float(abs(me).mean()); baseline_spread_mae=float(abs(bme).mean())
    total_mae=float(abs(te).mean()); baseline_total_mae=float(abs(bte).mean())
    metrics={"games":int(len(result)),"date_start":str(result.date.min().date()),"date_end":str(result.date.max().date()),
      "spread_mae":spread_mae,"baseline_spread_mae":baseline_spread_mae,
      "spread_mae_improvement_pct":float(100*(baseline_spread_mae-spread_mae)/baseline_spread_mae) if baseline_spread_mae else None,
      "spread_rmse":float((me**2).mean()**.5),"total_mae":total_mae,"baseline_total_mae":baseline_total_mae,
      "total_mae_improvement_pct":float(100*(baseline_total_mae-total_mae)/baseline_total_mae) if baseline_total_mae else None,
      "total_rmse":float((te**2).mean()**.5),"home_win_brier":float(((p-y)**2).mean()),
      "home_win_log_loss":float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
      "home_win_accuracy":float(((p>=.5)==y).mean()),
      "note":"Chronological diagnostics only; fixed margin SD is provisional. Not ROI or evidence of a betting edge."}
    return result,metrics
