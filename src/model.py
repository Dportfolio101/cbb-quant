import math
import numpy as np
import pandas as pd
HOME_COURT_POINTS=3.0
def ratings_as_of(games,as_of=None):
 if games.empty:return pd.DataFrame()
 cutoff=pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)
 d=games[games.date<cutoff].dropna(subset=['team','opponent','points','opp_points','poss_est']).copy();d=d[d.poss_est.between(40,100)]
 if d.empty:return pd.DataFrame()
 d['raw_off']=100*d.points/d.poss_est;d['raw_def']=100*d.opp_points/d.poss_est
 lo=100*d.points.sum()/d.poss_est.sum();ld=100*d.opp_points.sum()/d.poss_est.sum();teams=sorted(set(d.team.astype(str))|set(d.opponent.astype(str)));off={t:lo for t in teams};deff={t:ld for t in teams}
 for _ in range(12):
  no={};nd={}
  for t in teams:
   own=d[d.team.astype(str)==t];against=d[d.opponent.astype(str)==t]
   no[t]=float(np.average(own.raw_off-np.array([deff.get(str(x),ld)-ld for x in own.opponent]),weights=own.poss_est)) if len(own) else lo
   nd[t]=float(np.average(against.raw_def-np.array([off.get(str(x),lo)-lo for x in against.team]),weights=against.poss_est)) if len(against) else ld
  off,deff=no,nd
 pace=d.groupby('team').poss_est.mean().to_dict();counts=d.groupby('team').size().to_dict()
 return pd.DataFrame([{'team':t,'off_adj':off[t],'def_adj':deff[t],'pace':float(pace.get(t,d.poss_est.mean())),'games':int(counts.get(t,0))} for t in teams])
def predict_matchup(ratings,away,home,neutral=False):
 if ratings.empty:raise ValueError('No historical games available.')
 x=ratings.set_index('team')
 if away not in x.index or home not in x.index:raise ValueError('One or both teams do not have ratings on this date.')
 a=x.loc[away];h=x.loc[home];pace=float(np.clip((a.pace+h.pace)/2,55,80));league=float((ratings.off_adj.mean()+ratings.def_adj.mean())/2)
 ae=float(np.clip(a.off_adj+h.def_adj-league,80,135));he=float(np.clip(h.off_adj+a.def_adj-league,80,135));ap=pace*ae/100;hp=pace*he/100+(0 if neutral else HOME_COURT_POINTS);margin=hp-ap
 p=.5*(1+math.erf(margin/(11.5*math.sqrt(2))))
 return {'away_points':ap,'home_points':hp,'total':ap+hp,'home_spread':-margin,'home_win_prob':p,'away_win_prob':1-p,'possessions':pace,'away_games':int(a.games),'home_games':int(h.games)}
