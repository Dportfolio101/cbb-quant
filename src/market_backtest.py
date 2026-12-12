"""Timestamp-aware comparisons against sportsbook closing markets."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .markets import implied_probability

REQUIRED={"date","home","away","home_spread","total"}


def _team_key(value):
    return re.sub(r"[^a-z0-9]","",str(value).lower())


def _read_table(source):
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path=Path(source)
    if path.suffix.lower() in {".parquet",".pq"}:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_sportsdatahq_closes(games_source, odds_source):
    """Load SportsDataHQ game_odds + games tables, retaining UTC capture times.

    Only rows explicitly labelled closing are used. game_id is retained for
    an exact join to ESPN-derived forecasts; team/date matching remains a
    fallback for canonical CSV sources.
    """
    games=_read_table(games_source)
    odds=_read_table(odds_source)
    def find_column(frame, candidates, label):
        lookup={str(c).strip().lower():c for c in frame.columns}
        for name in candidates:
            if name in lookup:
                return lookup[name]
        raise ValueError(f"SportsDataHQ {label} table missing one of: {', '.join(candidates)}")
    gid_g=find_column(games,["game_id","gameid"],"games")
    gid_o=find_column(odds,["game_id","gameid"],"game_odds")
    date_col=find_column(games,["date","start_time","startdate","commence_time"],"games")
    home_col=find_column(games,["home","home_team","home_display_name","hometeam"],"games")
    away_col=find_column(games,["away","away_team","away_display_name","awayteam"],"games")
    snap_col=find_column(odds,["snapshot_type","snapshottype"],"game_odds")
    capture_col=find_column(odds,["captured_at","capturedat"],"game_odds")
    required_odds={
        "home_spread":find_column(odds,["spread_home","home_spread"],"game_odds"),
        "total":find_column(odds,["total","over_under"],"game_odds"),
    }
    aliases={
        "home_moneyline":["ml_home","home_moneyline"],
        "away_moneyline":["ml_away","away_moneyline"],
        "provider":["bookmaker","provider","sportsbook"],
    }
    selected=games[[gid_g,date_col,home_col,away_col]].copy()
    selected.columns=["game_id","date","home","away"]
    selected["game_id"]=selected.game_id.astype(str)
    lines=odds.copy()
    lines["game_id"]=lines[gid_o].astype(str)
    lines=lines[lines[snap_col].astype(str).str.lower().eq("closing")].copy()
    lines["captured_at"]=pd.to_datetime(lines[capture_col],utc=True,errors="coerce")
    lines=lines.dropna(subset=["captured_at"])
    lines["home_spread"]=pd.to_numeric(lines[required_odds["home_spread"]],errors="coerce")
    lines["total"]=pd.to_numeric(lines[required_odds["total"]],errors="coerce")
    for target,candidates in aliases.items():
        source_col=next((odds[c] for c in odds.columns if str(c).strip().lower() in candidates),None)
        lines[target]=source_col if source_col is not None else (np.nan if target!="provider" else "unknown")
    lines["home_moneyline"]=pd.to_numeric(lines.home_moneyline,errors="coerce")
    lines["away_moneyline"]=pd.to_numeric(lines.away_moneyline,errors="coerce")
    out=lines.merge(selected,on="game_id",how="inner",validate="many_to_one")
    if out.empty:
        raise ValueError("No closing rows joined to the SportsDataHQ games table.")
    out["date"]=pd.to_datetime(out.date,utc=True,errors="coerce").dt.tz_convert(None).dt.normalize()
    out=out.dropna(subset=["date","home_spread","total","captured_at"])
    if out.empty:
        raise ValueError("No timestamped closing rows contain valid spread and total values.")
    out["snapshot_type"]="closing"
    return out[["game_id","date","home","away","home_spread","total","home_moneyline",
                "away_moneyline","provider","captured_at","snapshot_type"]]


def prepare_market_closes(frame):
    missing=REQUIRED-set(frame.columns)
    if missing:
        raise ValueError("Closing-line CSV missing columns: "+", ".join(sorted(missing)))
    d=frame.copy()
    d["date"]=pd.to_datetime(d["date"],errors="coerce",utc=True).dt.tz_convert(None).dt.normalize()
    for col in ["home_spread","total","home_moneyline","away_moneyline"]:
        if col not in d: d[col]=np.nan
        d[col]=pd.to_numeric(d[col],errors="coerce")
    if "captured_at" in d:
        d["captured_at"]=pd.to_datetime(d.captured_at,utc=True,errors="coerce")
    if "captured_at" in d:
        d["capture_earliest_utc"]=d["captured_at"]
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
    if "game_id" in d and d.game_id.notna().all():
        d["game_id"]=d.game_id.astype(str)
        keys=["game_id"]+keys
    agg={"home_spread":"median","total":"median","market_home_win_prob":"median",
         "home":"first","away":"first"}
    if "captured_at" in d:
        agg.update({"captured_at":"max","capture_earliest_utc":"min"})
    if "snapshot_type" in d:
        agg["snapshot_type"]="first"
    if "market_source" in d:
        agg["market_source"]="first"
    out=d.groupby(keys,as_index=False).agg(agg)
    if "provider" in d:
        counts=d.groupby(keys,dropna=False).provider.nunique().rename("provider_count").reset_index()
        out=out.merge(counts,on=keys,how="left",validate="one_to_one")
    return out


def compare_to_closing_market(forecasts, market_rows, team_aliases=None):
    if forecasts.empty: raise ValueError("No walk-forward forecasts to compare.")
    markets=prepare_market_closes(market_rows)
    if markets.empty: raise ValueError("No valid closing market rows after validation.")
    f=forecasts.copy()
    f["date"]=pd.to_datetime(f.date,errors="coerce").dt.normalize()
    aliases=team_aliases or {}
    f["home_key"]=f.home.map(lambda value: aliases.get(_team_key(value),_team_key(value)))
    f["away_key"]=f.away.map(lambda value: aliases.get(_team_key(value),_team_key(value)))
    if "game_id" in f and "game_id" in markets:
        f["game_id"]=f.game_id.astype(str)
        merged=f.merge(markets,on=["game_id","date","home_key","away_key"],how="inner",suffixes=("","_market"))
    else:
        merged=f.merge(markets,on=["date","home_key","away_key"],how="inner",suffixes=("","_market"))
    if merged.empty:
        raise ValueError("No games matched. Check ESPN game IDs, dates and team names.")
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
      "note":"This is a market-line benchmark, not ROI or CLV. Public archives labelled latest_pregame select the latest available timestamp at or before tipoff and are not guaranteed to be the final close. CBBD latest_recorded lines have no quote timestamp or explicit closing flag and must be treated as unverified snapshots. Price-aware ROI and CLV require bet-time prices, comparable close timestamps, and realistic execution assumptions."
    }
    if "captured_at" in merged:
        result["market_timestamp_start_utc"]=str(merged.captured_at.min())
        result["market_timestamp_end_utc"]=str(merged.captured_at.max())
        # Backward-compatible names for the SportsDataHQ close importer.
        result["market_close_timestamp_start_utc"]=str(merged.captured_at.min())
        result["market_close_timestamp_end_utc"]=str(merged.captured_at.max())
        result["timestamped_games"]=int(merged.captured_at.notna().sum())
    if "snapshot_type" in merged:
        result["market_snapshot_type"]=str(merged.snapshot_type.iloc[0])
    if "market_source" in merged:
        result["market_source"]=str(merged.market_source.iloc[0])
    if "provider_count" in merged:
        result["mean_books_per_game"]=float(merged.provider_count.mean())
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
