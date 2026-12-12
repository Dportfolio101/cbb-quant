"""Chronological game-level backtesting with pregame-only ratings."""
import math
import numpy as np
import pandas as pd
from .model import ratings_as_of,predict_matchup,estimate_home_court_points,estimate_team_hca_from_residuals,estimate_venue_hca_from_residuals,MARGIN_SD_PROVISIONAL

def build_game_table(team_games,return_audit=False):
    required={"game_id","date","team","opponent","points","opp_points","poss_est","is_home","is_away"}
    missing=required-set(team_games.columns)
    if missing: raise ValueError("Backtest requires: "+", ".join(sorted(missing)))
    rows=[]
    audit={"candidate_game_ids":int(team_games.game_id.nunique()),"paired_games":0,
           "missing_venue_flag_games":0,"neutral_site_games":0,"non_neutral_games":0,
           "invalid_home_away_pairs":0,"date_mismatch_games":0,
           "score_reciprocity_mismatch_games":0,"duplicate_team_rows":0}
    data=team_games.dropna(subset=["game_id","date","team","opponent","points","opp_points","poss_est"])
    for game_id,g in data.groupby("game_id",sort=False):
        h,a=g[g.is_home],g[g.is_away]
        if len(h)!=1 or len(a)!=1:
            audit["invalid_home_away_pairs"]+=1
            continue
        if g.team.astype(str).duplicated().any():
            audit["duplicate_team_rows"]+=1
            continue
        h,a=h.iloc[0],a.iloc[0]
        if pd.Timestamp(h.date).normalize()!=pd.Timestamp(a.date).normalize():
            audit["date_mismatch_games"]+=1
            continue
        if not (np.isclose(float(h.points),float(a.opp_points)) and
                np.isclose(float(a.points),float(h.opp_points))):
            audit["score_reciprocity_mismatch_games"]+=1
            continue
        if str(h.team)!=str(a.opponent) or str(a.team)!=str(h.opponent):
            if "team_id" not in g or "opponent_id" not in g:
                audit["invalid_home_away_pairs"]+=1
                continue
            if h.team_id!=a.opponent_id or a.team_id!=h.opponent_id:
                audit["invalid_home_away_pairs"]+=1
                continue
        audit["paired_games"]+=1
        neutral=h.get("neutral_site",pd.NA)
        if pd.isna(neutral):
            audit["missing_venue_flag_games"]+=1
            continue
        neutral=bool(neutral)
        audit["neutral_site_games" if neutral else "non_neutral_games"]+=1
        rows.append({"game_id":game_id,"date":pd.Timestamp(min(h.date,a.date)).normalize(),"home":str(h.team),"away":str(a.team),
                     "home_points":float(h.points),"away_points":float(a.points),"neutral":neutral,
                     "venue_id":h.get("venue_id",pd.NA),"venue_name":h.get("venue_name",pd.NA),
                     "venue_city":h.get("venue_city",pd.NA),"venue_state":h.get("venue_state",pd.NA),
                     "attendance":h.get("attendance",np.nan)})
    table=pd.DataFrame(rows).sort_values(["date","game_id"]).reset_index(drop=True) if rows else pd.DataFrame()
    return (table,audit) if return_audit else table

def walk_forward_backtest(team_games,min_team_games=3,max_games=1500,use_four_factors=False,venue_adjustment_points=0.0,team_specific_hca=False,team_hca_prior_games=8.0,team_hca_half_life_days=365.0,team_hca_global_prior_games=200.0,venue_specific_hca=False,venue_hca_prior_games=30.0,venue_hca_half_life_days=730.0):
    table,venue_audit=build_game_table(team_games,return_audit=True)
    if table.empty: return pd.DataFrame(),{"error":"No paired games with schedule neutral-site metadata. Download schedule files too.","venue_data_quality":venue_audit}
    if max_games: table=table.tail(int(max_games)).copy()
    forecasts=[]
    past_residuals=[]
    past_home_residuals=[]
    past_venue_residuals=[]
    date_groups=list(table.groupby("date",sort=True))
    for date_index,(date,slate) in enumerate(date_groups,1):
        if date_index==1 or date_index%10==0 or date_index==len(date_groups):
            print(f"Backtest progress: {date_index}/{len(date_groups)} dates; {len(forecasts)} forecasts",flush=True)
        ratings=ratings_as_of(team_games,date,venue_adjustment_points=venue_adjustment_points)
        if ratings.empty: continue
        estimated_hca=estimate_home_court_points(team_games,date)
        eligible=set(ratings.loc[ratings.games>=min_team_games,"team"])
        history=team_games.loc[team_games.date<date]
        baseline_total=float(2*history.points.mean()) if not history.empty else np.nan
        calibration_by_site={}
        for neutral_flag in (False,True):
            prior=[item for item in past_residuals if item[2] is neutral_flag]
            if prior:
                residual_frame=pd.DataFrame(prior,columns=["date","residual","neutral"])
                age=(date-residual_frame.date).dt.total_seconds()/86400
                weights=np.power(.5,np.maximum(age,0)/45.0)
                raw_offset=float(np.average(residual_frame.residual,weights=weights))
                effective_n=float(weights.sum()**2/(weights**2).sum())
                offset=raw_offset*effective_n/(effective_n+100.0)
            else:
                offset=0.0
            calibration_by_site[neutral_flag]=offset
        day_residuals=[]
        day_home_residuals=[]
        day_venue_residuals=[]
        for game in slate.itertuples(index=False):
            if game.home not in eligible or game.away not in eligible: continue
            try:
                neutral_pred=None
                if (team_specific_hca or venue_specific_hca) and not game.neutral:
                    neutral_pred=predict_matchup(ratings,game.away,game.home,neutral=True,
                                                 home_court_points=0.0,use_four_factors=use_four_factors)
                    if venue_specific_hca:
                        hca_detail=estimate_venue_hca_from_residuals(
                            past_venue_residuals,game.venue_id,date,
                            venue_prior_games=venue_hca_prior_games,
                            half_life_days=venue_hca_half_life_days,
                            global_prior_games=team_hca_global_prior_games)
                        game_hca=hca_detail["points"]
                    else:
                        hca_detail=estimate_team_hca_from_residuals(
                            past_home_residuals,game.home,date,
                            team_prior_games=team_hca_prior_games,
                            half_life_days=team_hca_half_life_days,
                            global_prior_games=team_hca_global_prior_games)
                        game_hca=hca_detail["points"]
                else:
                    hca_detail={"points": estimated_hca, "team_effective_games": 0.0,
                                "venue_effective_games": 0.0,"global_effective_games": 0.0}
                    game_hca=0.0 if game.neutral else estimated_hca
                pred=predict_matchup(ratings,game.away,game.home,neutral=game.neutral,
                                     home_court_points=game_hca,use_four_factors=use_four_factors)
            except (ValueError,KeyError): continue
            margin=game.home_points-game.away_points; total=game.home_points+game.away_points
            baseline_margin=0.0 if game.neutral else game_hca
            calibration_offset=calibration_by_site[bool(game.neutral)]
            calibrated_margin=pred["home_margin"]+calibration_offset
            forecasts.append({"game_id":game.game_id,"date":date,"home":game.home,"away":game.away,"neutral":game.neutral,
              "venue_id":game.venue_id,"venue_name":game.venue_name,"venue_city":game.venue_city,
              "venue_state":game.venue_state,"attendance":game.attendance,
              "actual_home":game.home_points,"actual_away":game.away_points,"pred_home":pred["home_points"],"pred_away":pred["away_points"],
              "pred_margin":pred["home_margin"],"calibration_offset":calibration_offset,"calibrated_margin":calibrated_margin,"actual_margin":margin,"pred_total":pred["total"],"actual_total":total,
              "baseline_margin":baseline_margin,"estimated_home_court":game_hca,"hca_team_effective_games":hca_detail.get("team_effective_games",0.0),
              "hca_venue_effective_games":hca_detail.get("venue_effective_games",0.0),
              "hca_global_effective_games":hca_detail["global_effective_games"],"baseline_total":baseline_total,
              "home_win_prob":pred["home_win_prob"],"calibrated_home_win_prob":0.5*(1+math.erf(calibrated_margin/(MARGIN_SD_PROVISIONAL*math.sqrt(2)))),"home_win":int(margin>0),"margin_error":pred["home_margin"]-margin,
              "total_error":pred["total"]-total,"calibrated_margin_error":calibrated_margin-margin,"baseline_margin_error":baseline_margin-margin,
              "baseline_total_error":baseline_total-total})
            day_residuals.append((date,margin-pred["home_margin"],bool(game.neutral)))
            if neutral_pred is not None:
                residual = margin-neutral_pred["home_margin"]
                day_home_residuals.append((date,game.home,residual))
                if not pd.isna(game.venue_id):
                    day_venue_residuals.append((date,game.venue_id,residual))
        # Do not let an earlier tip on this calendar date calibrate a later tip on the same date.
        past_residuals.extend(day_residuals)
        past_home_residuals.extend(day_home_residuals)
        past_venue_residuals.extend(day_venue_residuals)
    result=pd.DataFrame(forecasts)
    if result.empty: return result,{"error":"No games met the minimum pregame sample requirement."}
    me=result.margin_error.to_numpy(); te=result.total_error.to_numpy()
    bme=result.baseline_margin_error.to_numpy(); bte=result.baseline_total_error.to_numpy()
    p=result.home_win_prob.clip(1e-6,1-1e-6).to_numpy(); cp=result.calibrated_home_win_prob.clip(1e-6,1-1e-6).to_numpy(); y=result.home_win.to_numpy()
    spread_mae=float(abs(me).mean()); baseline_spread_mae=float(abs(bme).mean())
    total_mae=float(abs(te).mean()); baseline_total_mae=float(abs(bte).mean())
    metrics={"games":int(len(result)),"date_start":str(result.date.min().date()),"date_end":str(result.date.max().date()),
      "spread_mae":spread_mae,"baseline_spread_mae":baseline_spread_mae,
      "spread_mae_improvement_pct":float(100*(baseline_spread_mae-spread_mae)/baseline_spread_mae) if baseline_spread_mae else None,
      "spread_rmse":float((me**2).mean()**.5),"total_mae":total_mae,"baseline_total_mae":baseline_total_mae,
      "total_mae_improvement_pct":float(100*(baseline_total_mae-total_mae)/baseline_total_mae) if baseline_total_mae else None,
      "total_rmse":float((te**2).mean()**.5),"home_win_brier":float(((p-y)**2).mean()),
      "calibrated_spread_mae":float(abs(result.calibrated_margin_error).mean()),
      "calibrated_home_win_brier":float(((cp-y)**2).mean()),
      "calibrated_home_win_log_loss":float(-np.mean(y*np.log(cp)+(1-y)*np.log(1-cp))),
      "calibrated_home_win_accuracy":float(((cp>=.5)==y).mean()),
      "home_win_log_loss":float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
      "home_win_accuracy":float(((p>=.5)==y).mean()),
      "venue_data_quality":venue_audit,
      "note":"Chronological diagnostics only; fixed margin SD is provisional. Not ROI or evidence of a betting edge.",
      "team_specific_hca_enabled":bool(team_specific_hca),
      "team_hca_prior_games":float(team_hca_prior_games),
      "team_hca_half_life_days":float(team_hca_half_life_days),
      "team_hca_global_prior_games":float(team_hca_global_prior_games),
      "venue_specific_hca_enabled":bool(venue_specific_hca),
      "venue_hca_prior_games":float(venue_hca_prior_games),
      "venue_hca_half_life_days":float(venue_hca_half_life_days),
      "ratings_venue_adjustment_points":float(venue_adjustment_points),
      "mean_estimated_home_court":float(result.loc[~result.neutral.astype(bool), "estimated_home_court"].mean()) if (~result.neutral.astype(bool)).any() else 0.0}

    def segment_summary(frame):
        if frame.empty:
            return {"games": 0}
        sp=frame.margin_error.to_numpy(dtype=float)
        tp=frame.total_error.to_numpy(dtype=float)
        probs=frame.home_win_prob.clip(1e-6,1-1e-6).to_numpy(dtype=float)
        outcomes=frame.home_win.to_numpy(dtype=float)
        return {
            "games":int(len(frame)),
            "mean_predicted_home_margin":float(frame.pred_margin.mean()),
            "mean_actual_home_margin":float(frame.actual_margin.mean()),
            "mean_home_margin_residual":float((frame.actual_margin-frame.pred_margin).mean()),
            "spread_mae":float(np.abs(sp).mean()),
            "total_mae":float(np.abs(tp).mean()),
            "actual_home_win_rate":float(outcomes.mean()),
            "mean_predicted_home_win_probability":float(probs.mean()),
            "home_win_brier":float(np.mean((probs-outcomes)**2)),
            "calibrated_mean_home_win_probability":float(frame.calibrated_home_win_prob.mean()),
            "calibrated_home_win_brier":float(np.mean((frame.calibrated_home_win_prob.to_numpy(dtype=float)-outcomes)**2)),
        }

    metrics["diagnostics"] = {
        "venue": {
            "non_neutral_home_games":segment_summary(result[~result.neutral.astype(bool)]),
            "neutral_site_games":segment_summary(result[result.neutral.astype(bool)]),
        },
        "model_side": {
            "home_favorites":segment_summary(result[result.pred_margin>0]),
            "away_favorites":segment_summary(result[result.pred_margin<0]),
            "pick_em":segment_summary(result[result.pred_margin==0]),
        },
        "home_margin_buckets": {},
    }
    absolute_margin=result.pred_margin.abs()
    bucket_edges=[-np.inf,3,6,10,15,np.inf]
    bucket_labels=["0_to_3","3_to_6","6_to_10","10_to_15","15_plus"]
    bucketed=pd.cut(absolute_margin,bins=bucket_edges,labels=bucket_labels,right=False)
    for label in bucket_labels:
        metrics["diagnostics"]["home_margin_buckets"][label]=segment_summary(result[bucketed==label])
    # Season-aware diagnostics prevent early-season buy-game slates from
    # distorting the interpretation of home-court and overall model errors.
    season_start = result.date.dt.year.where(result.date.dt.month >= 7, result.date.dt.year - 1)
    result["season"] = season_start.astype(int).astype(str) + "-" + (season_start + 1).astype(int).astype(str).str[-2:]
    result["calendar_month"] = result.date.dt.strftime("%Y-%m")

    def grouped_diagnostics(column):
        summaries = {}
        for key, frame in result.groupby(column, sort=True):
            summaries[str(key)] = segment_summary(frame)
            summaries[str(key)]["spread_bias_actual_minus_predicted"] = float((frame.actual_margin - frame.pred_margin).mean())
            summaries[str(key)]["total_bias_actual_minus_predicted"] = float((frame.actual_total - frame.pred_total).mean())
        return summaries

    metrics["diagnostics"]["by_season"] = grouped_diagnostics("season")
    metrics["diagnostics"]["by_calendar_month"] = grouped_diagnostics("calendar_month")
    return result,metrics
