"""The data path: per-match table -> inputs -> parts -> decision rows -> training rows."""
import numpy as np
import pandas as pd
import pytest

from src import matches, model as M, pipeline


def raw_match(**kw):
    base = dict(element=1, name="A B", position="DEF", team="Ars", opponent="Che", fixture=1, GW=1,
                kickoff_time="2026-08-16T14:00:00Z", was_home=True, team_h_score=1, team_a_score=0,
                minutes=90, goals_scored=0, assists=0, expected_goals=0.1, expected_assists=0.1, bonus=0, bps=20,
                saves=0, defensive_contribution=0, influence=20, creativity=5, threat=5, total_points=6,
                yellow_cards=0, red_cards=0, goals_conceded=0, clean_sheets=1, own_goals=0, penalties_missed=0,
                penalties_saved=0, value=50, selected=1000, starts=1)
    base.update(kw)
    return base


def test_points_breakdown_adds_up():
    v = pd.DataFrame([
        # DEF: 2 + goal 6 + assist 3 + CS 4 + bonus 3 + DefCon 2 = 20
        raw_match(goals_scored=1, assists=1, bonus=3, defensive_contribution=11, total_points=20),
        # GK away, 6 saves (2 pts), conceded 2 (-1), 2 for playing, 1 yellow (-1) = 2
        raw_match(element=2, name="K P", position="GKP", fixture=1, was_home=False, team="Che", opponent="Ars",
                  saves=6, goals_conceded=2, clean_sheets=0, yellow_cards=1, total_points=2),
        raw_match(element=2, name="K P", position="GKP", was_home=False, team="Che", opponent="Ars"),  # duplicate
        raw_match(element=3, name="Boss", position="AM"),                                             # not a player
    ])
    m = matches.standardise(v, "2026-27")
    assert len(m) == 2 and set(m["position"]) == {"DEF", "GK"}
    d, k = m.set_index("name").loc["A B"], m.set_index("name").loc["K P"]
    assert d["defcon_pts"] == 2 and d["rest"] == 0 and (d["gf"], d["ga"]) == (1, 0)
    assert k["save_pts"] == 2 and k["gc_pts"] == -1 and k["rest"] == -1 and (k["gf"], k["ga"]) == (0, 1)
    assert matches.standardise(v, "2024-25").set_index("name").loc["A B", "defcon_pts"] == 0   # no DefCon then


def season(n_players=40, n_matches=12, seed=0):
    """A synthetic season: 4 clubs, players with steady minutes, some benched or hurt."""
    rng = np.random.default_rng(seed)
    clubs, rows = ["Ars", "Che", "Liv", "Mci"], []
    for gw in range(1, n_matches + 1):
        pairs = [(clubs[(gw + i) % 4], clubs[(gw + i + 2) % 4]) for i in range(0, 4, 2)]
        for f, (h, a) in enumerate(pairs):
            hs, as_ = rng.poisson(1.4), rng.poisson(1.1)
            for p in range(n_players):
                team = clubs[p % 4]
                if team not in (h, a):
                    continue
                pos = ["GK", "DEF", "MID", "FWD"][p % 4 if p >= 4 else 0]
                mins = 0 if (p % 10 == 9 and gw > 6) else int(rng.choice([0, 30, 90], p=[0.1, 0.2, 0.7]))
                goals = rng.poisson(0.3) if mins else 0
                rows.append(raw_match(element=p, name=f"P{p}", position=pos, team=team,
                                      opponent=a if team == h else h, fixture=gw * 10 + f, GW=gw,
                                      kickoff_time=(pd.Timestamp("2026-08-15T15:00Z") + pd.Timedelta(weeks=gw)).isoformat(),
                                      was_home=team == h, team_h_score=hs, team_a_score=as_, minutes=mins,
                                      goals_scored=goals, expected_goals=goals * 0.8 + 0.05, assists=0,
                                      clean_sheets=int(mins >= 60 and (as_ if team == h else hs) == 0),
                                      goals_conceded=as_ if team == h else hs, total_points=2 * bool(mins) + 4 * goals,
                                      value=40 + p, selected=100 * p))
    return matches.standardise(pd.DataFrame(rows), "2026-27")


class FlatMarket:
    def lam(self, team, opp, home, lead):
        return (1.6, 1.1) if home else (1.2, 1.5)


def people(cur):
    p = cur.drop_duplicates("element")[["element", "name", "team", "position"]].copy()
    p["web_name"], p["price"], p["ownership"] = p["name"], 5.0, 5.0
    p["status"], p["chance"], p["news"], p["ep_next"] = "a", None, "", 2.0
    for c in M.SETPIECES:
        p[c] = 0
    return p


def test_inputs_use_only_matches_before_the_deadline():
    cur = season()
    when = cur.loc[cur["GW"] == 6, "kickoff"].min()
    f = M.player_features(cur, when)
    before = cur[(cur["kickoff"] < when) & (cur["name"] == "P5")]
    assert np.isclose(f.loc["P5", "minutes_3"], before["minutes"].tail(3).mean())
    assert np.isclose(f.loc["P5", "minutes_38"], before["minutes"].mean())
    tf = M.team_features(cur, when)
    one = cur[(cur["kickoff"] < when)].groupby(["fixture", "team"])["expected_goals"].sum()
    fx = one.xs("Ars", level="team").index[-1]
    other = one.loc[fx].drop("Ars").iloc[0]
    assert np.isclose(tf.loc["Ars", "xga_1"], other)          # xGA is the opponent's xG


def test_decision_rows_freeze_the_injured_and_drop_the_unknown():
    cur = season()
    when = cur["kickoff"].max() + pd.Timedelta(days=1)
    ppl = pd.concat([people(cur), people(cur).iloc[:1].assign(element=999, name="New Signing")])
    sched = pd.DataFrame({"team": ["Ars", "Che", "Liv", "Mci"], "opponent": ["Che", "Ars", "Mci", "Liv"],
                          "home": [1.0, 0.0, 1.0, 0.0], "fixture": [500, 500, 501, 501], "g": 13})
    rows = pipeline.decision_rows("2026-27", 13, when, ppl, cur, sched, FlatMarket())
    assert "New Signing" not in set(rows["name"])                       # no matches: no projection
    hurt = rows[rows["name"] == "P9"].iloc[0]                           # no minutes since GW6
    assert hurt["if_fit"] and hurt["minutes_5"] > 0                      # projected from his last appearances
    assert not rows[rows["name"] == "P5"]["if_fit"].any()
    assert rows["lam_for"].notna().all() and rows["team_gf_5"].notna().all()
    assert rows["pool"].dtype == bool


def test_fit_predict_parts_add_up(tmp_path, monkeypatch):
    cur = season(n_players=80, n_matches=20)
    sched_all = []
    for t in range(6, 19):
        when = cur.loc[cur["GW"] == t, "kickoff"].min()
        played = cur[cur["GW"] == t][["team", "opponent", "was_home", "fixture"]].drop_duplicates()
        sched = played.rename(columns={"was_home": "home"}).assign(home=lambda d: d["home"].astype(float), g=t)
        r = pipeline.decision_rows("2026-27", t, when, people(cur), cur, sched, FlatMarket())
        sched_all.append(r)
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    for i, r in enumerate(sched_all):
        r.to_parquet(snaps / f"s{i:02d}.parquet")
    empty = sched_all[0].iloc[:0].rename(columns={"name": "player"})
    empty = empty.assign(**{c: pd.Series(dtype=float) for c in pipeline.OUTCOMES})
    empty.to_parquet(tmp_path / "hist.parquet")
    monkeypatch.setattr(pipeline, "SNAPSHOTS", snaps)
    monkeypatch.setattr(pipeline, "HISTORY", tmp_path / "hist.parquet")
    train = pipeline.training_rows(cur)
    assert len(train) and not train["player"].isin(sched_all[-1].loc[sched_all[-1]["if_fit"], "name"]).all()
    assert train["total_points"].notna().all()
    m = M.fit(train, n_jobs=2)
    test = sched_all[-1]
    parts = M.predict_parts(m, test, "2026-27")
    assert np.allclose(parts[["p0", "p1", "p2"]].sum(axis=1), 1, atol=1e-5)
    gk = (test["position"] == "GK").to_numpy()
    assert np.allclose(parts.loc[gk, "clean_sheets"], parts.loc[gk, "p2"] * 4 * np.exp(-test.loc[gk, "lam_against"]))
    assert (parts.loc[test["position"] != "GK", "saves"] == 0).all()
    assert parts[M.PARTS].sum(axis=1).between(-1, 20).all()


@pytest.mark.skipif(not pipeline.TABLE.exists(), reason="no projections table yet")
def test_app_renders_every_tab(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from src import fpl
    t = pd.read_parquet(pipeline.TABLE)
    squad = list(t.drop_duplicates("element").groupby("position").head(4)["element"].head(15))
    teams = [{"name": n, "short_name": n[:3].upper()} for n in t["team"].unique()]
    monkeypatch.setattr(fpl, "get", lambda path: {"picks": [{"element": e} for e in squad],
                                                  "entry_history": {"bank": 15}})
    monkeypatch.setattr(fpl, "bootstrap", lambda: {"teams": teams})
    monkeypatch.setenv("FPL_TEAM_FILE", str(tmp_path / "team_id.txt"))   # not the real saved ID
    at = AppTest.from_file("app.py", default_timeout=60)
    at.session_state["team"] = "https://fantasy.premierleague.com/entry/77/event/16"   # a pasted link
    at.session_state["out"] = squad[5]          # replace one of the squad (one run: AppTest 1.47 cannot
    at.run()                                    # rerun a segmented control)
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "real edge" in text
    assert at.query_params["team"] in ("77", ["77"])
    assert (tmp_path / "team_id.txt").read_text().strip() == "77"


@pytest.mark.skipif(not pipeline.TABLE.exists(), reason="no projections table yet")
def test_squad_page_asks_for_an_id_when_none_is_known(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("FPL_TEAM_FILE", str(tmp_path / "team_id.txt"))
    at = AppTest.from_file("app.py", default_timeout=60)
    at.session_state["team"] = ""
    at.run()
    assert not at.exception
    assert any("Paste an FPL manager ID" in i.value for i in at.info)


def test_parse_team_id():
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "app.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "parse_team_id")
    ns = {"re": __import__("re")}
    exec(compile(ast.Module([fn], []), "app.py", "exec"), ns)
    parse = ns["parse_team_id"]
    assert parse("1249513") == 1249513
    assert parse(" https://fantasy.premierleague.com/entry/42/event/16 ") == 42
    assert parse("hello") is None and parse("") is None


def test_selling_price_rule(monkeypatch):
    from src import fpl
    api = {
        "entry/1/history/": {"chips": [{"name": "freehit", "event": 12}]},
        "entry/1/transfers/": [
            {"element_in": 1, "element_in_cost": 61, "event": 5, "time": "2026-09-01"},     # bought at 6.1
            {"element_in": 2, "element_in_cost": 80, "event": 12, "time": "2026-11-26"},    # Free Hit: reverted
        ],
        "entry/1/": {"started_event": 1},
        "element-summary/2/": {"history": [{"round": 1, "value": 75}]},                     # kept since GW1 at 7.5
        "element-summary/3/": {"history": [{"round": 1, "value": 50}]},
    }
    monkeypatch.setattr(fpl, "get", lambda path: api[path])
    sell = fpl.selling_prices(1, [1, 2, 3], {1: 6.9, 2: 7.8, 3: 4.7})
    assert sell == {1: 6.5, 2: 7.6, 3: 4.7}     # +0.8 -> +0.4; +0.3 -> +0.1 (rounded down); a fall is passed on


def test_market_odds_file_with_no_premier_league_games(tmp_path):
    """Midweek, fixtures.csv can hold only lower leagues: no own odds, not a crash."""
    from src import market
    f = tmp_path / "fixtures.csv"
    f.write_text("Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5\n"
                 "E2,15/12/2026,19:45,Barnsley,Oxford,3.2,4.1,1.95,1.48,2.6\n")
    m = market._matches(f)
    assert m.empty and list(m.columns) == ["date", "home", "away", "lam_h", "lam_a"]
