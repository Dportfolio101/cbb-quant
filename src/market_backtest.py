"""Compare walk-forward forecasts with historical closing market lines.

Canonical CSV columns:
date,home,away,home_spread,total,home_moneyline,away_moneyline,provider
home_spread is the home team's handicap (e.g. home favorite -4.5).
Moneylines are American odds. One row per provider/game is supported.
"""
import re
import numpy as np
import pandas as pd
from .markets import implied_probability

REQUIRED={"date","home","away","home_spread","total"}

def _team_key(value):
    return re.sub(r"[^a-z0-9]","",str(value).lower())

def prepare_market_closes(frame):
    missing=REQUIRED-set(frame.columns)
    if missing:
        raise ValueError("Closing-line CSV missing columns: "+", ".join(sorted(missing)))
    d=frame.copy()
    d["date"]=pd.to_datetime(d["date"],errors="coerce",utc=True).dt.tz_convert(None).dt.normalize()
    for col in ["home_spread","total","home_moneyline","away_moneyline"]:
        if col not in d: d[col]=np.nan
        d[col]=pd.to_numeric(d[col],errors="coerce")
    d["home_key"]=d.home.map(_team_key)
    d["away_key"]=d.away.map(_team_key)
    d=d.dropna(subset=["date","home_spread","total"])
    d=d[(d.home_key!="")&(d.away_key!="")]
    if d.empty: return d
    def no_vig(row):
        try:
            hp=implied_probability(row.home_moneyline)
            ap=implied_probability(row.away_moneyline)
            return hp/(hp+ap)
        except (ValueError,TypeError,ZeroDivisionError):
            return np.nan
    d["market_home_win_prob"] = d.apply(no_vig,axis=1)
    keys=["date","home_key","away_key"]
    # Median across books avoids selecting one provider as the consensus.
    agg={"home_spread":"median","total":"median","market_home_win_prob":"median",
         "home":"first","away":"first"}
    return d.groupby(keys,as_index=False).agg(agg)

def compare_to_closing_market(forecasts, market_rows):
    if forecasts.empty: raise ValueError("No walk-forward forecasts to compare.")
    markets=prepare_market_closes(market_rows)
    if markets.empty: raise ValueError("No valid closing market rows after validation.")
    f=forecasts.copy()
    f["date"]=pd.to_datetime(f.date,errors="coerce").dt.normalize()
    f["home_key"]=f.home.map(_team_key); f["away_key"]=f.away.map(_team_key)
    merged=f.merge(markets,on=["date","home_key","away_key"],how="inner",suffixes=("","_market"))
    if merged.empty:
        raise ValueError("No games matched. Check dates and team names in the closing-line CSV.")
    y=merged.home_win.to_numpy(dtype=float)
    p=np.clip(merged.home_win_prob.to_numpy(dtype=float),1e-6,1-1e-6)
    result={
      "matched_games":int(len(merged)),
      "unmatched_forecasts":int(len(f)-len(merged)),
      "spread_model_mae_vs_results":float(np.abs(merged.pred_margin-merged.actual_margin).mean()),
      "spread_market_mae_vs_results":float(np.abs(-merged.home_spread-merged.actual_margin).mean()),
      "total_model_mae_vs_results":float(np.abs(merged.pred_total-merged.actual_total).mean()),
      "total_market_mae_vs_results":float(np.abs(merged.total-merged.actual_total).mean()),
      "model_home_win_brier":float(np.mean((p-y)**2)),
      "model_home_win_log_loss":float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
      "note":"Closing-line comparison is not ROI or CLV. Moneyline benchmark is reported only where both sides' prices are present."
    }
    if "calibrated_home_win_prob" in merged:
        cp=np.clip(merged.calibrated_home_win_prob.to_numpy(dtype=float),1e-6,1-1e-6)
        result["calibrated_model_home_win_brier"]=float(np.mean((cp-y)**2))
        result["calibrated_model_home_win_log_loss"]=float(-np.mean(y*np.log(cp)+(1-y)*np.log(1-cp)))
    valid=merged.market_home_win_prob.notna()
    if valid.any():
        q=np.clip(merged.loc[valid,"market_home_win_prob"].to_numpy(dtype=float),1e-6,1-1e-6)
        yy=y[valid.to_numpy()]
        result["market_home_win_brier"]=float(np.mean((q-yy)**2))
        result["market_home_win_log_loss"]=float(-np.mean(yy*np.log(q)+(1-yy)*np.log(1-q)))
        result["moneyline_games"]=int(valid.sum())
    return merged,result
