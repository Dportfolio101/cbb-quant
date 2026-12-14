"""Chronological game-level backtesting with pregame-only ratings."""
import math
import numpy as np
import pandas as pd
from .model import ratings_as_of,predict_matchup,estimate_home_court_points,estimate_home_court_points_by_team,estimate_home_court_from_residuals,MARGIN_SD_PROVISIONAL
from .torvik import torvik_ratings_as_of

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
                     "home_points":float(h.points),"away_points":float(a.points),"neutral":neutral})
    table=pd.DataFrame(rows).sort_values(["date","game_id"]).reset_index(drop=True) if rows else pd.DataFrame()
    return (table,audit) if return_audit else table

def walk_forward_backtest(team_games,min_team_games=3,max_games=1500,use_four_factors=False,venue_adjustment_points=0.0,torvik_archive=None,torvik_weight=0.25,ratings_cache=None):
    table,venue_audit=build_game_table(team_games,return_audit=True)
    if table.empty: return pd.DataFrame(),{"error":"No paired games with schedule neutral-site metadata. Download schedule files too.","venue_data_quality":venue_audit}
    if max_games: table=table.tail(int(max_games)).copy()
    forecasts=[]
    past_residuals=[]
    past_total_residuals=[]
    # Team-level residuals are computed against a neutral-court forecast. Their
    # home/away difference therefore estimates venue impact after opponent adjustment.
    past_team_residuals=[]
    # Conditional venue calibration learns only from completed non-neutral games.
    # Buckets are based on the neutral-court rating margin, not the HCA-adjusted line.
    past_conditional_residuals=[]
    def neutral_margin_bucket(value):
        value=float(value)
        if value <= -8: return "away_8_plus"
        if value < -3: return "away_3_to_8"
        if value <= 3: return "near_pickem"
        if value < 8: return "home_3_to_8"
        return "home_8_plus"
    date_groups=list(table.groupby("date",sort=True))
    for date_index,(date,slate) in enumerate(date_groups,1):
        if date_index==1 or date_index%10==0 or date_index==len(date_groups):
            print(f"Backtest progress: {date_index}/{len(date_groups)} dates; {len(forecasts)} forecasts",flush=True)
        cache_key=(pd.Timestamp(date).value,float(venue_adjustment_points))
        if ratings_cache is not None and cache_key in ratings_cache:
            ratings=ratings_cache[cache_key]
        else:
            ratings=ratings_as_of(team_games,date,venue_adjustment_points=venue_adjustment_points)
            if ratings_cache is not None:
                ratings_cache[cache_key]=ratings
        if ratings.empty: continue
        torvik_snapshot=(torvik_ratings_as_of(torvik_archive,date)
                         if torvik_archive is not None and not torvik_archive.empty else pd.DataFrame())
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
        day_total_residuals=[]
        day_team_residuals=[]
        day_conditional_residuals=[]
        # Conditional offsets use strictly earlier non-neutral games in the same
        # neutral-rating-margin bucket, with recency weighting and shrinkage.
        conditional_offsets={}
        for bucket in ("away_8_plus","away_3_to_8","near_pickem","home_3_to_8","home_8_plus"):
            prior=[item for item in past_conditional_residuals if item[1]==bucket]
            if prior:
                frame=pd.DataFrame(prior,columns=["date","bucket","residual"])
                age=(date-frame.date).dt.total_seconds()/86400
                weights=np.power(.5,np.maximum(age,0)/45.0)
                raw=float(np.average(frame.residual,weights=weights))
                effective_n=float(weights.sum()**2/(weights**2).sum())
                conditional_offsets[bucket]=raw*effective_n/(effective_n+50.0)
            else:
                conditional_offsets[bucket]=0.0
        # Total calibration is estimated only from completed prior dates. Shrink
        # the recency-weighted offset toward zero to avoid overreacting early.
        if past_total_residuals:
            total_residual_frame=pd.DataFrame(past_total_residuals,columns=["date","residual"])
            total_age=(date-total_residual_frame.date).dt.total_seconds()/86400
            total_weights=np.power(.5,np.maximum(total_age,0)/45.0)
            raw_total_offset=float(np.average(total_residual_frame.residual,weights=total_weights))
            total_effective_n=float(total_weights.sum()**2/(total_weights**2).sum())
            total_calibration_offset=raw_total_offset*total_effective_n/(total_effective_n+100.0)
        else:
            total_calibration_offset=0.0
        requested_home_teams=slate.home.astype(str).unique().tolist()
        raw_hca_by_team=estimate_home_court_points_by_team(
            team_games,date,requested_home_teams
        )
        if len(past_team_residuals) >= 100:
            residual_frame=pd.DataFrame(past_team_residuals,columns=["date","team","venue","residual"])
            hca_by_team=estimate_home_court_from_residuals(
                residual_frame,date,requested_home_teams,prior_points=3.0,
                prior_games=200,team_prior_games=20,half_life_days=180
            )
            hca_method="opponent_adjusted_residuals"
        else:
            # Warm-up fallback: retain the historical split estimate until enough
            # genuinely pregame model residuals have accumulated.
            hca_by_team=raw_hca_by_team
            hca_method="historical_split_warmup"
        for game in slate.itertuples(index=False):
            estimated_hca=hca_by_team.get(str(game.home),3.0)
            raw_hca=raw_hca_by_team.get(str(game.home),3.0)
            if game.home not in eligible or game.away not in eligible: continue
            try:
                pred=predict_matchup(ratings,game.away,game.home,neutral=game.neutral,home_court_points=estimated_hca,use_four_factors=use_four_factors)
                neutral_pred=predict_matchup(ratings,game.away,game.home,neutral=True,home_court_points=0.0,use_four_factors=use_four_factors)
                if torvik_snapshot.empty:
                    torvik_pred=pred
                else:
                    torvik_pred=predict_matchup(ratings,game.away,game.home,neutral=game.neutral,home_court_points=estimated_hca,
                        use_four_factors=use_four_factors,torvik_ratings=torvik_snapshot,torvik_weight=torvik_weight)
            except (ValueError,KeyError): continue
            margin=game.home_points-game.away_points; total=game.home_points+game.away_points
            neutral_rating_margin=float(neutral_pred["home_margin"])
            conditional_bucket=neutral_margin_bucket(neutral_rating_margin)
            conditional_offset=0.0 if game.neutral else conditional_offsets[conditional_bucket]
            conditional_margin=float(pred["home_margin"]+conditional_offset)
            baseline_margin=0.0 if game.neutral else estimated_hca
            calibration_offset=calibration_by_site[bool(game.neutral)]
            calibrated_margin=pred["home_margin"]+calibration_offset
            forecasts.append({"game_id":game.game_id,"date":date,"home":game.home,"away":game.away,"neutral":game.neutral,
              "actual_home":game.home_points,"actual_away":game.away_points,"pred_home":pred["home_points"],"pred_away":pred["away_points"],
              "pred_margin":pred["home_margin"],"neutral_rating_margin":neutral_rating_margin,"neutral_margin_bucket":conditional_bucket,
              "conditional_venue_offset":conditional_offset,"conditional_venue_margin":conditional_margin,
              "conditional_venue_margin_error":conditional_margin-margin,
              "calibration_offset":calibration_offset,"calibrated_margin":calibrated_margin,"actual_margin":margin,"pred_total":pred["total"],"calibrated_total":pred["total"]+total_calibration_offset,"total_calibration_offset":total_calibration_offset,"actual_total":total,
              "baseline_margin":baseline_margin,"baseline_total":baseline_total,"estimated_home_court":estimated_hca,
              "home_win_prob":pred["home_win_prob"],"calibrated_home_win_prob":0.5*(1+math.erf(calibrated_margin/(MARGIN_SD_PROVISIONAL*math.sqrt(2)))),"home_win":int(margin>0),"margin_error":pred["home_margin"]-margin,
              "hca_estimation_method":hca_method,"raw_split_hca":raw_hca,
              "torvik_model_used":bool(torvik_pred["torvik_model_used"]),
              "torvik_team_match_count":int(torvik_pred["torvik_team_match_count"]),
              "torvik_snapshot_date":(torvik_snapshot.torvik_snapshot_date.iloc[0] if not torvik_snapshot.empty else pd.NaT),
              "torvik_pred_margin":torvik_pred["home_margin"],"torvik_pred_total":torvik_pred["total"],
              "torvik_margin_error":torvik_pred["home_margin"]-margin,"torvik_total_error":torvik_pred["total"]-total,
              "raw_split_margin_error":(neutral_pred["home_margin"]+(0.0 if game.neutral else raw_hca))-margin,
              "total_error":pred["total"]-total,"calibrated_total_error":pred["total"]+total_calibration_offset-total,"calibrated_margin_error":calibrated_margin-margin,"baseline_margin_error":baseline_margin-margin,
              "baseline_total_error":baseline_total-total})
            day_residuals.append((date,margin-pred["home_margin"],bool(game.neutral)))
            day_total_residuals.append((date,total-pred["total"]))
            # Neutral-site games contain no venue signal. For non-neutral games,
            # compare actual team margins with a strictly pregame neutral forecast.
            if not game.neutral:
                day_conditional_residuals.append((date,conditional_bucket,margin-pred["home_margin"]))
                neutral_residual=margin-neutral_pred["home_margin"]
                day_team_residuals.append((date,str(game.home),"home",neutral_residual))
                day_team_residuals.append((date,str(game.away),"away",-neutral_residual))
        # Same-day results are only admitted after every game on that date is forecast.
        past_residuals.extend(day_residuals)
        past_total_residuals.extend(day_total_residuals)
        past_team_residuals.extend(day_team_residuals)
        past_conditional_residuals.extend(day_conditional_residuals)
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
      "spread_rmse":float((me**2).mean()**.5),"total_mae":total_mae,"calibrated_total_mae":float(np.abs(result.calibrated_total_error.to_numpy(dtype=float)).mean()),"mean_total_calibration_offset":float(result.total_calibration_offset.mean()),"baseline_total_mae":baseline_total_mae,
      "total_mae_improvement_pct":float(100*(baseline_total_mae-total_mae)/baseline_total_mae) if baseline_total_mae else None,
      "total_rmse":float((te**2).mean()**.5),"home_win_brier":float(((p-y)**2).mean()),
      "calibrated_spread_mae":float(abs(result.calibrated_margin_error).mean()),
      "conditional_venue_calibration": {
        "spread_mae":float(result.conditional_venue_margin_error.abs().mean()),
        "spread_rmse":float(np.mean(result.conditional_venue_margin_error.to_numpy(dtype=float)**2)**0.5),
        "mean_bias_actual_minus_predicted":float((result.actual_margin-result.conditional_venue_margin).mean()),
        "mean_offset_non_neutral":float(result.loc[~result.neutral.astype(bool),"conditional_venue_offset"].mean()) if (~result.neutral.astype(bool)).any() else 0.0,
        "games_with_nonzero_offset":int((result.conditional_venue_offset.abs()>1e-9).sum()),
        "bucket_summary":{}
      },
      "calibrated_home_win_brier":float(((cp-y)**2).mean()),
      "calibrated_home_win_log_loss":float(-np.mean(y*np.log(cp)+(1-y)*np.log(1-cp))),
      "calibrated_home_win_accuracy":float(((cp>=.5)==y).mean()),
      "home_win_log_loss":float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
      "home_win_accuracy":float(((p>=.5)==y).mean()),
      "venue_data_quality":venue_audit,
      "home_court_comparison": {
        "walk_forward_selected_hca_spread_mae": spread_mae,
        "raw_historical_split_spread_mae": float(np.abs(result.raw_split_margin_error.to_numpy(dtype=float)).mean()),
        "spread_mae_improvement_pct_vs_raw_split": float(100 * (
            np.abs(result.raw_split_margin_error.to_numpy(dtype=float)).mean() - spread_mae
        ) / np.abs(result.raw_split_margin_error.to_numpy(dtype=float)).mean())
        if np.abs(result.raw_split_margin_error.to_numpy(dtype=float)).mean() else None,
        "estimation_method_counts": {
            str(key): int(value) for key, value in result.hca_estimation_method.value_counts().items()
        },
        "mean_residual_based_hca": float(result.estimated_home_court.mean()),
        "mean_raw_split_hca": float(result.raw_split_hca.mean()),
      },
      "note":"Chronological diagnostics only; fixed margin SD is provisional. Not ROI or evidence of a betting edge."}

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

    torvik_used = result[result.torvik_model_used.astype(bool)]
    metrics["torvik_blend_comparison"] = {
        "configured_weight": float(torvik_weight),
        "games_with_both_team_ratings": int(len(torvik_used)),
        "coverage_pct": float(100 * len(torvik_used) / len(result)) if len(result) else 0.0,
        "snapshot_start": str(torvik_used.torvik_snapshot_date.min().date()) if not torvik_used.empty else None,
        "snapshot_end": str(torvik_used.torvik_snapshot_date.max().date()) if not torvik_used.empty else None,
        "baseline_spread_mae_on_matched_games": float(torvik_used.margin_error.abs().mean()) if not torvik_used.empty else None,
        "torvik_blend_spread_mae": float(torvik_used.torvik_margin_error.abs().mean()) if not torvik_used.empty else None,
        "spread_mae_change": float(torvik_used.torvik_margin_error.abs().mean() - torvik_used.margin_error.abs().mean()) if not torvik_used.empty else None,
        "baseline_total_mae_on_matched_games": float(torvik_used.total_error.abs().mean()) if not torvik_used.empty else None,
        "torvik_blend_total_mae": float(torvik_used.torvik_total_error.abs().mean()) if not torvik_used.empty else None,
        "total_mae_change": float(torvik_used.torvik_total_error.abs().mean() - torvik_used.total_error.abs().mean()) if not torvik_used.empty else None,
        "note": "Matched-game comparison only; blend uses the latest archive snapshot strictly before game date. Negative MAE change is better."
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
    for bucket in ("away_8_plus","away_3_to_8","near_pickem","home_3_to_8","home_8_plus"):
        frame=result[(~result.neutral.astype(bool)) & (result.neutral_margin_bucket==bucket)]
        metrics["conditional_venue_calibration"]["bucket_summary"][bucket]={
            "games":int(len(frame)),
            "bias_actual_minus_predicted":float((frame.actual_margin-frame.conditional_venue_margin).mean()) if len(frame) else None,
            "spread_mae":float(frame.conditional_venue_margin_error.abs().mean()) if len(frame) else None,
            "mean_offset":float(frame.conditional_venue_offset.mean()) if len(frame) else None,
        }
    metrics["diagnostics"]["by_calendar_month"] = grouped_diagnostics("calendar_month")
    return result,metrics
