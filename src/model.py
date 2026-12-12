"""Opponent-adjusted team strength baseline with time decay and shrinkage."""
import math
import numpy as np
import pandas as pd
HOME_COURT_POINTS=3.0
MARGIN_SD_PROVISIONAL=11.5

def _cutoff(value):
    ts=pd.Timestamp(value)
    return ts.tz_convert(None) if ts.tzinfo is not None else ts

def ratings_as_of(games, as_of=None, half_life_days=45, prior_games=5):
    if games.empty: return pd.DataFrame()
    if half_life_days<=0 or prior_games<0: raise ValueError("Invalid decay or prior.")
    cutoff=_cutoff(as_of) if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)
    required=["date","team","opponent","points","opp_points","poss_est"]
    missing=set(required)-set(games.columns)
    if missing: raise ValueError("Missing model fields: "+", ".join(sorted(missing)))
    d=games.loc[games.date<cutoff].dropna(subset=required).copy()
    d=d[d.poss_est.between(45,90)&(d.points>=0)&(d.opp_points>=0)]
    if d.empty: return pd.DataFrame()
    d["team"]=d.team.astype(str); d["opponent"]=d.opponent.astype(str)
    age=(cutoff-d.date).dt.total_seconds().div(86400).clip(lower=0)
    d["weight"]=np.power(.5,age/float(half_life_days))
    d["raw_off"]=100*d.points/d.poss_est; d["raw_def"]=100*d.opp_points/d.poss_est
    total=d.weight.sum()
    league_off=float((d.raw_off*d.weight).sum()/total); league_def=float((d.raw_def*d.weight).sum()/total)
    teams=sorted(set(d.team)|set(d.opponent))
    off=pd.Series(league_off,index=teams,dtype=float); deff=pd.Series(league_def,index=teams,dtype=float)
    for _ in range(20):
        adj=d.raw_off-(d.opponent.map(deff).fillna(league_def).to_numpy()-league_def)
        num=(pd.Series(adj,index=d.index)*d.weight).groupby(d.team).sum(); den=d.groupby("team").weight.sum()
        no=(num+league_off*prior_games)/(den+prior_games)
        # Defensive performance belongs to the team in the row; adjust for the opponent's offense.
        adjd=d.raw_def-(d.opponent.map(off).fillna(league_off).to_numpy()-league_off)
        numd=(pd.Series(adjd,index=d.index)*d.weight).groupby(d.team).sum(); dend=d.groupby("team").weight.sum()
        nd=(numd+league_def*prior_games)/(dend+prior_games)
        off=no.reindex(teams).fillna(league_off); deff=nd.reindex(teams).fillna(league_def)
    pn=(d.poss_est*d.weight).groupby(d.team).sum(); pdn=d.groupby("team").weight.sum()
    pace=(pn/pdn).reindex(teams).fillna(d.poss_est.mean())
    counts=d.groupby("team").size().reindex(teams).fillna(0)
    effective=d.groupby("team").weight.sum().reindex(teams).fillna(0)

    def weighted_ratio(numerator, denominator):
        n=(numerator*d.weight).groupby(d.team).sum(min_count=1).reindex(teams)
        den=(denominator*d.weight).groupby(d.team).sum(min_count=1).reindex(teams)
        return n/den.replace(0,np.nan)

    missing_rate=pd.Series(np.nan,index=teams,dtype=float)
    efg=weighted_ratio(d.fgm+0.5*d.fg3m,d.fga) if {"fgm","fg3m","fga"}.issubset(d.columns) else missing_rate
    tov_rate=weighted_ratio(d.tov,d.poss_est) if "tov" in d.columns else missing_rate
    ft_rate=weighted_ratio(d.fta,d.fga) if {"fta","fga"}.issubset(d.columns) else missing_rate
    return pd.DataFrame({"team":teams,"off_adj":off.to_numpy(),"def_adj":deff.to_numpy(),"pace":pace.to_numpy(),
        "games":counts.astype(int).to_numpy(),"effective_games":effective.to_numpy(),
        "efg_pct":efg.to_numpy(),"tov_pct":tov_rate.to_numpy(),"ft_rate":ft_rate.to_numpy()})

def predict_matchup(ratings,away,home,neutral=False,home_court_points=HOME_COURT_POINTS,margin_sd=MARGIN_SD_PROVISIONAL):
    if ratings.empty: raise ValueError("No historical games available before prediction date.")
    if margin_sd<=0: raise ValueError("margin_sd must be positive.")
    x=ratings.set_index("team")
    if away not in x.index or home not in x.index: raise ValueError("One or both teams lack pregame ratings.")
    a=x.loc[away]; h=x.loc[home]
    pace=float(np.clip((a.pace+h.pace)/2,55,82))
    league=float((ratings.off_adj.mean()+ratings.def_adj.mean())/2)
    ae=float(np.clip(a.off_adj+h.def_adj-league,80,135))
    he=float(np.clip(h.off_adj+a.def_adj-league,80,135))
    base_away=pace*ae/100; base_home=pace*he/100
    hca=0.0 if neutral else float(home_court_points)
    ap=base_away-hca/2; hp=base_home+hca/2
    margin=hp-ap; p=.5*(1+math.erf(margin/(float(margin_sd)*math.sqrt(2))))
    return {"away_points":float(ap),"home_points":float(hp),"total":float(ap+hp),"home_margin":float(margin),"home_spread":float(-margin),"home_win_prob":float(p),"away_win_prob":float(1-p),"possessions":pace,"away_games":int(a.games),"home_games":int(h.games),"probability_status":"PROVISIONAL - not calibrated"}
