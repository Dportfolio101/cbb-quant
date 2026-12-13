import json
import pandas as pd
import pytest

from src.torvik_hca import COLUMNS, parse_game_stats, estimate_hca


def _row(date, team, opp, venue, oe=110, de=90, adj_oe=110, adj_de=90, muid="g"):
    values=[date,1,team,"X",opp,venue,"W, 80-70",adj_oe,adj_de,oe,.5,.15,.3,.25,
            de,.5,.15,.3,.25,50,"X",1,2026,68,muid,"Coach","Coach2",10,.5,"[]",0]
    return values


def test_parser_maps_schema_and_rejects_changes():
    frame=parse_game_stats(json.dumps([_row("11/01/25","Alpha","Beta","H"),
                                       _row("11/01/25","Beta","Alpha","A")]))
    assert len(frame)==2 and frame.iloc[0].venue=="H"
    assert frame.iloc[0].adj_oe==110
    with pytest.raises(ValueError,match="31 fields"):
        parse_game_stats([[1,2,3]])


def test_estimator_is_strictly_pregame_and_uses_reciprocal_rows():
    rows=[]
    for i in range(6):
        rows.extend([
            _row(f"2025-11-{i+1:02d}","Alpha",f"OppH{i}","H",oe=114,muid=f"h{i}"),
            _row(f"2025-11-{i+1:02d}",f"OppH{i}","Alpha","A",oe=86,muid=f"h{i}"),
            _row(f"2025-11-{i+1:02d}",f"OppA{i}","Alpha","H",oe=86,muid=f"a{i}"),
            _row(f"2025-11-{i+1:02d}","Alpha",f"OppA{i}","A",oe=86,muid=f"a{i}"),
        ])
    frame=pd.DataFrame(rows,columns=COLUMNS)
    estimate=estimate_hca(frame,"2025-12-01",["Alpha"],league_prior_games=0,team_prior_games=0)
    assert estimate["Alpha"]>0
    future=estimate_hca(frame,"2025-11-01",["Alpha"],league_prior_games=0,team_prior_games=0)
    assert future=={"Alpha":3.0}


def test_estimator_falls_back_without_both_venues():
    frame=pd.DataFrame([_row("2025-11-01","Alpha","Beta","H")],columns=COLUMNS)
    assert estimate_hca(frame,"2025-12-01",["Alpha"])=={"Alpha":3.0}



def test_hca_backtest_compares_both_methods_on_same_chronological_games():
    from src.torvik_hca import compare_hca_backtest
    games = pd.DataFrame([
        {"game_id":"g1","date":pd.Timestamp("2025-11-01"),"team":"Alpha","opponent":"Beta",
         "points":80,"opp_points":70,"poss_est":68,"is_home":True,"is_away":False,"neutral_site":False},
        {"game_id":"g1","date":pd.Timestamp("2025-11-01"),"team":"Beta","opponent":"Alpha",
         "points":70,"opp_points":80,"poss_est":68,"is_home":False,"is_away":True,"neutral_site":False},
        {"game_id":"g2","date":pd.Timestamp("2025-11-05"),"team":"Beta","opponent":"Alpha",
         "points":75,"opp_points":70,"poss_est":68,"is_home":True,"is_away":False,"neutral_site":False},
        {"game_id":"g2","date":pd.Timestamp("2025-11-05"),"team":"Alpha","opponent":"Beta",
         "points":70,"opp_points":75,"poss_est":68,"is_home":False,"is_away":True,"neutral_site":False},
    ])
    rows=[]
    for gid, date, home, away in [("g1","2025-11-01","Alpha","Beta"),("g2","2025-11-05","Beta","Alpha")]:
        rows.extend([_row(date,home,away,"H",muid=gid),_row(date,away,home,"A",muid=gid)])
    torvik=pd.DataFrame(rows,columns=COLUMNS)
    forecasts, metrics=compare_hca_backtest(games,torvik,max_games=None,min_team_games=1)
    assert set(forecasts.method)=={"internal_split","torvik_adjusted_residual"}
    assert metrics["methods"]["internal_split"]["forecasts"]==metrics["methods"]["torvik_adjusted_residual"]["forecasts"]
