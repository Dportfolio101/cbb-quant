import pandas as pd
import pytest
from src.data import normalize_columns,prepare_games
from src.model import ratings_as_of,predict_matchup
from src.markets import american_to_decimal,decimal_to_american,moneyline_ev
from src.backtest import build_game_table

def sample_games():
    rows=[]
    for date,home,away,hp,ap in [("2025-11-01","Alpha","Beta",80,70),("2025-11-04","Beta","Gamma",72,68),("2025-11-08","Gamma","Alpha",65,75),("2025-11-12","Alpha","Gamma",82,66)]:
        gid=f"{date}-{home}"
        for team,opp,pts,opp_pts,side in [(home,away,hp,ap,"home"),(away,home,ap,hp,"away")]:
            rows.append({"game_id":gid,"date":pd.Timestamp(date),"team":team,"opponent":opp,"points":pts,"opp_points":opp_pts,
              "poss_est":68.0,"is_home":side=="home","is_away":side=="away","neutral_site":False})
    return pd.DataFrame(rows)

def test_real_sportsdataverse_columns_normalize():
    raw=pd.DataFrame({"game_id":[1],"game_date":["2026-01-01"],"team_display_name":["Alpha"],
      "opponent_team_display_name":["Beta"],"team_score":[80],"opponent_team_score":[70],
      "field_goals_attempted":[55],"free_throws_attempted":[20],"offensive_rebounds":[10],"turnovers":[12],"team_home_away":["home"]})
    d=normalize_columns(raw)
    assert d.loc[0,"team"]=="Alpha" and d.loc[0,"opponent"]=="Beta" and d.loc[0,"points"]==80
    p=prepare_games(d,pd.DataFrame({"game_id":[1],"neutral_site":[True]}))
    assert bool(p.loc[0,"is_home"]) and bool(p.loc[0,"neutral_site"]) and p.loc[0,"poss_est"]>0

def test_cutoff_excludes_same_day():
    r=ratings_as_of(sample_games(),"2025-11-08")
    assert r.games.sum()==4

def test_predictions_are_sane():
    r=ratings_as_of(sample_games(),"2025-11-20")
    f=predict_matchup(r,"Beta","Alpha")
    assert 55<=f["possessions"]<=82 and 0<f["home_win_prob"]<1
    assert f["home_win_prob"]+f["away_win_prob"]==pytest.approx(1)

def test_neutral_removes_home_advantage():
    r=ratings_as_of(sample_games(),"2025-11-20")
    h=predict_matchup(r,"Beta","Alpha",False); n=predict_matchup(r,"Beta","Alpha",True)
    assert h["home_points"]-n["home_points"]==pytest.approx(1.5)
    assert h["away_points"]-n["away_points"]==pytest.approx(-1.5)
    assert h["total"]==pytest.approx(n["total"])

def test_moneyline_math():
    assert american_to_decimal(-110)==pytest.approx(1.9090909)
    assert decimal_to_american(2)==pytest.approx(100)
    assert moneyline_ev(.55,-110,100)["ev"]>0

def test_zero_odds_invalid():
    with pytest.raises(ValueError): american_to_decimal(0)

def test_game_table_pairs_both_sides():
    t=build_game_table(sample_games())
    assert len(t)==4 and not t.neutral.any()


def test_missing_box_score_inputs_do_not_become_zero():
    raw=pd.DataFrame({"fga":[50],"fta":[None],"orb":[8],"tov":[10]})
    prepared=prepare_games(raw)
    assert pd.isna(prepared.loc[0,"poss_est"])

def test_defensive_adjustment_is_assigned_to_defending_team():
    rows=[]
    for i,(home,away,hp,ap) in enumerate([("Alpha","Beta",80,100),("Alpha","Gamma",80,60),("Beta","Gamma",100,60)]):
        for team,opp,pts,opp_pts in [(home,away,hp,ap),(away,home,ap,hp)]:
            rows.append({"date":pd.Timestamp("2025-11-01"),"team":team,"opponent":opp,
                "points":pts,"opp_points":opp_pts,"poss_est":68.0})
    ratings=ratings_as_of(pd.DataFrame(rows),"2025-11-02",prior_games=0)
    # Once opponent offense is accounted for, each defense faced opponents of known
    # offensive strength and should land on the same underlying 80-points-per-100 level.
    assert ratings.def_adj.max()-ratings.def_adj.min()<1e-8

def test_weighted_four_factor_diagnostics():
    rows=[]
    for team,opp in [("Alpha","Beta"),("Beta","Alpha")]:
        rows.append({"date":pd.Timestamp("2025-11-01"),"team":team,"opponent":opp,
            "points":80,"opp_points":70,"poss_est":68.0,"fga":50,"fgm":25,
            "fg3m":5,"fta":10,"tov":10})
    ratings=ratings_as_of(pd.DataFrame(rows),"2025-11-02")
    alpha=ratings.set_index("team").loc["Alpha"]
    assert alpha.efg_pct==pytest.approx(.55)
    assert alpha.tov_pct==pytest.approx(10/68)
    assert alpha.ft_rate==pytest.approx(.20)

def test_walk_forward_reports_baseline_comparisons():
    from src.backtest import walk_forward_backtest
    forecasts,metrics=walk_forward_backtest(sample_games(),min_team_games=1,max_games=None)
    assert not forecasts.empty
    assert "baseline_margin_error" in forecasts and "baseline_total_error" in forecasts
    assert metrics["baseline_spread_mae"]>=0 and metrics["baseline_total_mae"]>=0
    assert "spread_mae_improvement_pct" in metrics and "total_mae_improvement_pct" in metrics
    assert "venue" in metrics["diagnostics"]
    assert "home_court_comparison" in metrics
    assert metrics["home_court_comparison"]["raw_historical_split_spread_mae"] >= 0
    assert "historical_split_warmup" in metrics["home_court_comparison"]["estimation_method_counts"]
    assert "home_favorites" in metrics["diagnostics"]["model_side"]
    assert sum(x["games"] for x in metrics["diagnostics"]["home_margin_buckets"].values()) == len(forecasts)

def test_backtest_groups_games_by_calendar_day():
    from src.backtest import build_game_table
    games=sample_games()
    first=games.game_id.iloc[0]
    second=games.game_id.iloc[2]
    games.loc[games.game_id==first,"date"]=pd.Timestamp("2025-11-01 10:00")
    games.loc[games.game_id==second,"date"]=pd.Timestamp("2025-11-01 21:30")
    table=build_game_table(games)
    same_day=table[table.date.dt.date==pd.Timestamp("2025-11-01").date()]
    assert len(same_day)==2
    assert (same_day.date.dt.hour==0).all()

def test_walk_forward_calibration_uses_only_prior_dates():
    from src.backtest import walk_forward_backtest
    forecasts,metrics=walk_forward_backtest(sample_games(),min_team_games=1,max_games=None)
    first_date=forecasts.date.min()
    first=forecasts[forecasts.date==first_date]
    assert (first.calibration_offset==0).all()
    assert first.calibrated_margin.notna().all()
    assert "calibrated_spread_mae" in metrics
    assert "calibrated_home_win_brier" in metrics
    assert forecasts.calibrated_home_win_prob.between(0, 1).all()
    assert 0 <= metrics["calibrated_home_win_brier"] <= 1

def test_same_day_games_share_identical_pregame_calibration():
    from src.backtest import walk_forward_backtest
    games=sample_games()
    same_day=pd.Timestamp("2025-11-15")
    extra=[]
    for gid,home,away,hp,ap in [
        ("same-day-a","Alpha","Beta",100,60),
        ("same-day-b","Gamma","Alpha",65,75),
    ]:
        for team,opp,pts,opp_pts,side in [
            (home,away,hp,ap,"home"),(away,home,ap,hp,"away")
        ]:
            extra.append({"game_id":gid,"date":same_day,"team":team,"opponent":opp,
                "points":pts,"opp_points":opp_pts,"poss_est":68.0,
                "is_home":side=="home","is_away":side=="away","neutral_site":False})
    games=pd.concat([games,pd.DataFrame(extra)],ignore_index=True)
    forecasts,_=walk_forward_backtest(games,min_team_games=1,max_games=None)
    same=forecasts[forecasts.date==same_day]
    assert len(same)==2
    assert same.calibration_offset.nunique()==1

def test_closing_market_import_and_comparison():
    from src.backtest import walk_forward_backtest
    from src.market_backtest import prepare_market_closes,compare_to_closing_market
    forecasts,_=walk_forward_backtest(sample_games(),min_team_games=1,max_games=None)
    first=forecasts.iloc[0]
    market=pd.DataFrame([
        {"date":first.date,"home":first.home,"away":first.away,"home_spread":-2.5,
         "total":145.5,"home_moneyline":-130,"away_moneyline":110,"provider":"Book A"},
        {"date":first.date,"home":first.home,"away":first.away,"home_spread":-3.0,
         "total":146.5,"home_moneyline":-125,"away_moneyline":105,"provider":"Book B"},
    ])
    normalized=prepare_market_closes(market)
    assert len(normalized)==1
    assert normalized.iloc[0].home_spread==pytest.approx(-2.75)
    matched,metrics=compare_to_closing_market(forecasts,market)
    assert len(matched)==1 and metrics["matched_games"]==1
    assert "market_home_win_brier" in metrics
    assert "calibrated_model_home_win_brier" in metrics

def test_market_import_rejects_ambiguous_spread_schema():
    from src.market_backtest import prepare_market_closes
    with pytest.raises(ValueError,match="home_spread"):
        prepare_market_closes(pd.DataFrame({"date":["2026-01-01"],"home":["A"],"away":["B"],"spread":[-2],"total":[140]}))


def test_offensive_rebounding_rate_uses_opponent_defensive_rebounds():
    rows=[]
    for team,opp,orb,opp_dreb in [("Alpha","Beta",10,25),("Beta","Alpha",5,30)]:
        rows.append({"date":pd.Timestamp("2025-11-01"),"game_id":"g1","team":team,"opponent":opp,
            "points":80,"opp_points":70,"poss_est":68.0,"fga":50,"fgm":25,"fg3m":5,
            "fta":10,"tov":10,"orb":orb,"dreb":opp_dreb})
    ratings=ratings_as_of(pd.DataFrame(rows),"2025-11-02")
    alpha=ratings.set_index("team").loc["Alpha"]
    assert alpha.orb_pct==pytest.approx(10/40)
    assert alpha.orb_pct_allowed==pytest.approx(5/30)


def test_four_factor_layer_activates_with_sufficient_team_profiles():
    rows=[]
    teams=[f"Team {i}" for i in range(90)]
    for i,team in enumerate(teams):
        for offset in (1, 7):
            opponent=teams[(i+offset)%len(teams)]
            gid=f"{i}-{offset}"
            # Create varied but valid box-score profiles across teams.
            fga=55+i%9
            fgm=22+i%12
            fg3m=5+i%6
            fta=12+i%8
            orb=5+i%7
            dreb=18+(i*3)%11
            tov=8+i%9
            for t,o,pts,opp_pts,fgm_v,fg3m_v,fga_v,fta_v,orb_v,dreb_v,tov_v in [
                (team,opponent,68+i%20,65,fgm,fg3m,fga,fta,orb,dreb,tov),
                (opponent,team,65,68+i%20,24,7,54,15,8,24,12),
            ]:
                rows.append({"date":pd.Timestamp("2025-11-01")+pd.Timedelta(days=i%5),
                    "game_id":gid,"team":t,"opponent":o,"points":pts,"opp_points":opp_pts,
                    "poss_est":68.0,"fga":fga_v,"fgm":fgm_v,"fg3m":fg3m_v,
                    "fta":fta_v,"orb":orb_v,"dreb":dreb_v,"tov":tov_v})
    ratings=ratings_as_of(pd.DataFrame(rows),"2025-11-10")
    forecast=predict_matchup(ratings,teams[0],teams[1],use_four_factors=True)
    assert forecast["four_factor_model_used"] is True
    assert forecast["four_factor_blend"]==pytest.approx(0.25)
    assert forecast["away_four_factor_efficiency"] is not None

 
def test_four_factor_layer_disabled_by_default():
    ratings = ratings_as_of(sample_games(), "2025-11-20")
    forecast = predict_matchup(ratings, "Beta", "Alpha")
    assert forecast["four_factor_model_used"] is False


def test_home_court_estimate_uses_only_prior_non_neutral_games():
    from src.model import estimate_home_court_points
    rows=[]
    for i in range(10):
        date=pd.Timestamp("2025-11-01")+pd.Timedelta(days=i)
        home,away=("Alpha","Beta") if i%2==0 else ("Beta","Alpha")
        gid=f"venue-{i}"
        rows.extend([
            {"game_id":gid,"date":date,"team":home,"opponent":away,"points":80,"opp_points":70,
             "is_home":True,"is_away":False,"neutral_site":False},
            {"game_id":gid,"date":date,"team":away,"opponent":home,"points":70,"opp_points":80,
             "is_home":False,"is_away":True,"neutral_site":False},
        ])
    # A neutral-site blowout must not affect the venue estimate.
    rows.extend([
        {"game_id":"neutral","date":pd.Timestamp("2025-11-15"),"team":"Alpha","opponent":"Beta","points":120,"opp_points":50,
         "is_home":True,"is_away":False,"neutral_site":True},
        {"game_id":"neutral","date":pd.Timestamp("2025-11-15"),"team":"Beta","opponent":"Alpha","points":50,"opp_points":120,
         "is_home":False,"is_away":True,"neutral_site":True},
    ])
    games=pd.DataFrame(rows)
    estimate = estimate_home_court_points(games, "2025-11-20", prior_games=0)
    assert estimate == pytest.approx(5.0)
    future = estimate_home_court_points(games, "2025-11-01", prior_games=0)
    assert future == pytest.approx(3.0)

def test_schedule_venue_metadata_overrides_box_score_and_parses_flags():
    from src.data import prepare_games
    raw=sample_games()
    first,second=raw.game_id.drop_duplicates().iloc[:2]
    raw.loc[raw.game_id==first,"neutral_site"]=False
    raw.loc[raw.game_id==second,"neutral_site"]=True
    schedules=pd.DataFrame({"game_id":[first,second],"neutral_site":["Y","N"]})
    prepared=prepare_games(raw,schedules)
    assert prepared.loc[prepared.game_id==first,"neutral_site"].eq(True).all()
    assert prepared.loc[prepared.game_id==second,"neutral_site"].eq(False).all()


def test_backtest_audits_missing_neutral_site_flags_instead_of_assuming_home():
    games=sample_games()
    missing_id=games.game_id.iloc[0]
    games["neutral_site"] = games["neutral_site"].astype("boolean")
    games.loc[games.game_id==missing_id,"neutral_site"]=pd.NA
    table,audit=build_game_table(games,return_audit=True)
    assert len(table)==3
    assert audit["paired_games"]==4
    assert audit["missing_venue_flag_games"]==1
    assert audit["neutral_site_games"]==0
    assert audit["non_neutral_games"]==3


def test_backtest_reports_season_and_month_diagnostics():
    from src.backtest import walk_forward_backtest
    forecasts, metrics = walk_forward_backtest(sample_games(), min_team_games=1, max_games=None)
    assert "season" in forecasts and "calendar_month" in forecasts
    assert metrics["diagnostics"]["by_season"]
    assert metrics["diagnostics"]["by_calendar_month"]
    assert all("spread_bias_actual_minus_predicted" in item
               for item in metrics["diagnostics"]["by_season"].values())

def test_backtest_separates_neutral_site_game_counts():
    games=sample_games()
    neutral_id=games.game_id.iloc[0]
    games.loc[games.game_id==neutral_id,"neutral_site"]=True
    table,audit=build_game_table(games,return_audit=True)
    assert audit["neutral_site_games"]==1
    assert audit["non_neutral_games"]==3
    assert table.loc[table.game_id==neutral_id,"neutral"].item() is True




def test_venue_adjustment_removes_home_court_points_from_non_neutral_games():
    from src.model import _apply_venue_adjustment

    games = sample_games().iloc[:2].copy()
    adjusted = _apply_venue_adjustment(games, 3.0)
    home = adjusted.is_home.astype(bool)
    away = adjusted.is_away.astype(bool)
    assert (adjusted.loc[home, "points"] == games.loc[home, "points"] - 1.5).all()
    assert (adjusted.loc[home, "opp_points"] == games.loc[home, "opp_points"] + 1.5).all()
    assert (adjusted.loc[away, "points"] == games.loc[away, "points"] + 1.5).all()
    assert (adjusted.loc[away, "opp_points"] == games.loc[away, "opp_points"] - 1.5).all()


def test_venue_neutral_rating_experiment_leaves_neutral_games_unchanged():
    from src.model import _apply_venue_adjustment

    games = sample_games().iloc[:2].copy()
    games["neutral_site"] = True
    adjusted = _apply_venue_adjustment(games, 3.0)
    pd.testing.assert_series_equal(games["points"], adjusted["points"], check_dtype=False)
    pd.testing.assert_series_equal(games["opp_points"], adjusted["opp_points"], check_dtype=False)


def test_team_specific_home_court_is_shrunk_toward_league_estimate():
    from src.model import estimate_home_court_points
    rows = []
    def add_game(gid, date, home, away, home_points, away_points):
        rows.extend([
            {"game_id":gid,"date":pd.Timestamp(date),"team":home,"opponent":away,
             "points":home_points,"opp_points":away_points,"is_home":True,"is_away":False,
             "neutral_site":False},
            {"game_id":gid,"date":pd.Timestamp(date),"team":away,"opponent":home,
             "points":away_points,"opp_points":home_points,"is_home":False,"is_away":True,
             "neutral_site":False},
        ])
    # Alpha's venue split differs from the league-wide mix.
    add_game("a1","2025-11-01","Alpha","B",80,70)
    add_game("a2","2025-11-03","Alpha","C",78,70)
    add_game("a3","2025-11-05","D","Alpha",75,70)
    add_game("a4","2025-11-07","E","Alpha",75,70)
    for i in range(12):
        add_game(f"x{i}",f"2025-11-{10+i:02d}",f"X{i}",f"Y{i}",70,75)
    games = pd.DataFrame(rows)
    league = estimate_home_court_points(games, "2025-12-01", prior_games=0)
    team = estimate_home_court_points(games, "2025-12-01", home_team="Alpha",
                                      prior_games=0, team_prior_games=0)
    assert team == pytest.approx(5.0)
    assert team != pytest.approx(league)



def test_vectorized_home_court_matches_scalar_team_estimate():
    from src.model import estimate_home_court_points, estimate_home_court_points_by_team
    games = sample_games()
    games["neutral_site"] = False
    games["points"] = games.apply(lambda row: 80 if row.is_home else 70, axis=1)
    teams = games.loc[games.is_home == True, "team"].astype(str).unique().tolist()
    estimates = estimate_home_court_points_by_team(games, "2025-11-20", teams)
    for team in teams:
        assert estimates[team] == pytest.approx(
            estimate_home_court_points(games, "2025-11-20", home_team=team)
        )



def test_home_court_estimate_weights_recent_venue_performance_more_heavily():
    from src.model import estimate_home_court_points_by_team
    rows = []

    def add(gid, date, home, away, home_points, away_points):
        rows.extend([
            {"game_id": gid, "date": pd.Timestamp(date), "team": home, "opponent": away,
             "points": home_points, "opp_points": away_points, "is_home": True,
             "is_away": False, "neutral_site": False},
            {"game_id": gid, "date": pd.Timestamp(date), "team": away, "opponent": home,
             "points": away_points, "opp_points": home_points, "is_home": False,
             "is_away": True, "neutral_site": False},
        ])

    # Older games imply a modest venue effect; the recent games show a much larger one.
    for i in range(6):
        add(f"old-{i}", f"2025-01-{i + 1:02d}", "Alpha", f"Old{i}", 72, 70)
        add(f"old-away-{i}", f"2025-01-{i + 1:02d}", f"Road{i}", "Alpha", 72, 70)
    for i in range(6):
        add(f"new-{i}", f"2025-12-{i + 1:02d}", "Alpha", f"New{i}", 80, 70)
        add(f"new-away-{i}", f"2025-12-{i + 1:02d}", f"RoadNew{i}", "Alpha", 80, 70)

    estimates = estimate_home_court_points_by_team(
        pd.DataFrame(rows), "2025-12-20", ["Alpha"],
        prior_games=0, team_prior_games=0, half_life_days=30,
    )
    assert estimates["Alpha"] > 4.5


def test_torvik_blend_activates_only_when_both_teams_match():
    ratings=ratings_as_of(sample_games(),"2025-11-20")
    torvik=pd.DataFrame([
        {"team":"Connecticut","torvik_adj_o":118.0,"torvik_adj_d":92.0,"torvik_tempo":69.0},
        {"team":"Alpha","torvik_adj_o":105.0,"torvik_adj_d":101.0,"torvik_tempo":71.0},
        {"team":"Beta","torvik_adj_o":108.0,"torvik_adj_d":98.0,"torvik_tempo":70.0},
    ])
    base=predict_matchup(ratings,"Beta","Alpha")
    blended=predict_matchup(ratings,"Beta","Alpha",torvik_ratings=torvik,torvik_weight=0.25)
    assert blended["torvik_model_used"] is True
    assert blended["torvik_team_match_count"]==2
    assert blended["torvik_blend_weight"]==pytest.approx(0.25)
    assert blended["home_margin"] != pytest.approx(base["home_margin"])


def test_torvik_blend_falls_back_when_either_team_is_unmatched():
    ratings=ratings_as_of(sample_games(),"2025-11-20")
    torvik=pd.DataFrame([
        {"team":"Alpha","torvik_adj_o":110.0,"torvik_adj_d":95.0,"torvik_tempo":68.0},
    ])
    base=predict_matchup(ratings,"Beta","Alpha")
    candidate=predict_matchup(ratings,"Beta","Alpha",torvik_ratings=torvik)
    assert candidate["torvik_model_used"] is False
    assert candidate["torvik_team_match_count"]==1
    assert candidate["home_margin"]==pytest.approx(base["home_margin"])


def test_torvik_backtest_blend_uses_prior_snapshots_only():
    from src.backtest import walk_forward_backtest
    games=sample_games()
    archive_rows=[]
    for date, values in [
        ("2025-11-02",{"Alpha":(112,96,68),"Beta":(108,99,69),"Gamma":(105,101,70)}),
        ("2025-11-06",{"Alpha":(113,95,68),"Beta":(109,98,69),"Gamma":(106,100,70)}),
        ("2025-11-10",{"Alpha":(114,94,68),"Beta":(110,97,69),"Gamma":(107,99,70)}),
    ]:
        for team,(off,deff,tempo) in values.items():
            archive_rows.append({"date":pd.Timestamp(date),"team":team,"adj_o":off,"adj_d":deff,"tempo":tempo})
    forecasts,metrics=walk_forward_backtest(
        games,min_team_games=1,max_games=None,torvik_archive=pd.DataFrame(archive_rows)
    )
    used=forecasts[forecasts.torvik_model_used]
    assert not used.empty
    assert (pd.to_datetime(used.torvik_snapshot_date)<used.date).all()
    assert metrics["torvik_blend_comparison"]["games_with_both_team_ratings"]==len(used)

def test_walk_forward_total_calibration_uses_only_prior_dates():
    from src.backtest import walk_forward_backtest
    forecasts, metrics = walk_forward_backtest(sample_games(), min_team_games=1, max_games=None)
    first_date = forecasts.date.min()
    first = forecasts[forecasts.date == first_date]
    assert (first.total_calibration_offset == 0).all()
    assert (first.calibrated_total == first.pred_total).all()
    for _, same_day in forecasts.groupby("date"):
        assert same_day.total_calibration_offset.nunique() == 1
    assert "calibrated_total_mae" in metrics
    assert metrics["calibrated_total_mae"] >= 0



def test_school_location_is_preferred_for_cross_source_team_matching():
    raw = pd.DataFrame({
        "team_location": ["Purdue", "Tennessee"],
        "team_display_name": ["Purdue Boilermakers", "Tennessee Volunteers"],
        "opponent_team_location": ["Tennessee", "Purdue"],
        "opponent_team_display_name": ["Tennessee Volunteers", "Purdue Boilermakers"],
    })
    normalized = normalize_columns(raw)
    assert normalized.team.tolist() == ["Purdue", "Tennessee"]
    assert normalized.opponent.tolist() == ["Tennessee", "Purdue"]
