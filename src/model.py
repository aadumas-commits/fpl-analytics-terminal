"""The projection model: one model, FPL per-match data plus betting odds.

For every player and every fixture up to eight gameweeks ahead it predicts
the parts of an FPL score: minutes (none / 1-59 / 60+), goals, assists,
bonus, saves and DefCon, from the player's recent FPL matches, his price,
ownership and set-piece duties, and the market's expected goals for and
against in that fixture. Goals start from his long-run share of his club's
chances (last season and this one) times the market's expected goals for his
club; the trees learn a correction to that. Clean sheets and goals conceded come from the
market's expected goals against. The parts add up to expected points.

Inputs are means over the player's last 1, 3, 5, 10 and 38 FPL matches this
season (a match he was registered for but did not play counts as zero
minutes), and the same windows of his club's and the opponent's goals and
FPL xG for and against. Last season is left out on purpose: inside the
windows it carried old roles into this season (rank correlation 0.372 vs
0.391 on 2024-25), and as separate averages it did not help either.
The evidence for every input group is in eval/DEVLOG.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.matches import CS_PTS, POSITIONS, goal_points

WINDOWS = [1, 3, 5, 10, 38]
STATS = ["minutes", "played60", "goals_scored", "assists", "expected_goals", "expected_assists",
         "bonus", "bps", "saves", "defensive_contribution", "influence", "creativity", "threat",
         "total_points", "yellow_cards", "red_cards", "goals_conceded", "clean_sheets", "own_goals",
         "penalties_missed", "penalties_saved"]
SETPIECES = ["pen1", "pen2", "fk1", "corner1"]
MARKET = ["lam_for", "lam_against"]
TEAM_STATS = ["gf", "ga", "xg", "xga"]
TEAM = [f"{side}_{s}_{w}" for side in ("team", "opp") for w in WINDOWS for s in TEAM_STATS]
FEATURES = (["home", "lead", "price", "ownership", "lr_share"] + [f"pos_{p}" for p in POSITIONS] + SETPIECES + MARKET
            + [f"{s}_{w}" for w in WINDOWS for s in STATS] + TEAM)
PARTS = ["appearance", "goals", "assists", "clean_sheets", "conceded", "bonus", "saves", "defcon", "other"]
PARAMS = dict(n_estimators=500, learning_rate=0.02, max_depth=4, subsample=0.7,
              colsample_bytree=0.5, min_child_weight=30, reg_lambda=5, verbosity=0, random_state=0)


def player_features(season_matches: pd.DataFrame, cutoff) -> pd.DataFrame:
    """One row per name: means over his last N matches this season before
    `cutoff` (src/matches.py table)."""
    past = season_matches[season_matches["kickoff"] < cutoff]
    g = past.groupby("name", sort=False)
    return pd.concat([g.tail(w).groupby("name")[STATS].mean().add_suffix(f"_{w}") for w in WINDOWS], axis=1)


def team_features(season_matches: pd.DataFrame, cutoff) -> pd.DataFrame:
    """One row per club: its goals and FPL xG for and against, averaged over
    its last N matches this season before `cutoff`."""
    m = season_matches[season_matches["kickoff"] < cutoff]
    tm = m.groupby(["fixture", "team"]).agg(kickoff=("kickoff", "first"), gf=("gf", "first"),
                                            ga=("ga", "first"), xg=("expected_goals", "sum")).reset_index()
    other = tm[["fixture", "team", "xg"]].rename(columns={"team": "_o", "xg": "xga"})
    tm = tm.merge(other, on="fixture").query("team != _o").sort_values("kickoff")
    g = tm.groupby("team", sort=False)
    return pd.concat([g.tail(w).groupby("team")[TEAM_STATS].mean().add_suffix(f"_{w}") for w in WINDOWS], axis=1)


def attach_team(rows: pd.DataFrame, tf: pd.DataFrame) -> pd.DataFrame:
    """Add team_* (the player's club) and opp_* inputs to rows with team and opponent."""
    rows = rows.merge(tf.add_prefix("team_"), left_on="team", right_index=True, how="left")
    return rows.merge(tf.add_prefix("opp_"), left_on="opponent", right_index=True, how="left")


def design_matrix(rows: pd.DataFrame) -> np.ndarray:
    cols = {c: ((rows["position"] == c[4:]).astype(float) if c.startswith("pos_")
                else pd.to_numeric(rows[c], errors="coerce") if c in rows.columns else np.nan)
            for c in FEATURES}
    return pd.DataFrame(cols, index=rows.index).to_numpy(dtype="float32")


LR_PRIOR = 5.0          # team goals' worth of the position average in a player's long-run share


def long_run_share(matches: pd.DataFrame, cutoff) -> pd.Series:
    """Per name: his share of his club's chances over every match in `matches`
    before `cutoff` (pass last season and this one), shrunk toward his
    position's average. Share = (xG + goals) / 2 over club xG x minutes / 90."""
    m = matches[matches["kickoff"] < cutoff]
    club = m.groupby(["fixture", "team"])["expected_goals"].sum().rename("club_xg")
    m = m.join(club, on=["fixture", "team"])
    m = m.assign(own=(m["expected_goals"] + m["goals_scored"]) / 2, exp=m["club_xg"] * m["minutes"] / 90)
    last_pos = m.groupby("name")["position"].last()
    g = m.groupby("name")[["own", "exp"]].sum()
    pos = m.groupby("position")[["own", "exp"]].sum()
    prior = (pos["own"] / pos["exp"]).reindex(last_pos).to_numpy()
    return pd.Series((g["own"].to_numpy() + LR_PRIOR * prior) / (g["exp"].to_numpy() + LR_PRIOR), index=g.index)


def _offset(rows: pd.DataFrame) -> np.ndarray:
    """log(the market's expected goals for his club in this fixture x his long-run share).
    The goals trees learn only a correction to this starting point."""
    lam = pd.to_numeric(rows["lam_for"], errors="coerce").fillna(1.35).clip(0.2, 5).to_numpy()
    share = pd.to_numeric(rows["lr_share"], errors="coerce").fillna(0.02).clip(0.002, 1.5).to_numpy()
    return np.log(lam * share)


def fit(train: pd.DataFrame, n_jobs: int = 8) -> dict:
    """`train`: one row per (player, decision gameweek, fixture) with FEATURES,
    `position`, `season` and what happened: minutes, goals_scored, assists,
    bonus, save_pts, defcon_pts, rest (all other points)."""
    from xgboost import XGBClassifier, XGBRegressor
    tr = train[(train["minutes_5"].fillna(0) > 0) & train["minutes"].notna()]
    X = design_matrix(tr)
    mcls = np.where(tr["minutes"] == 0, 0, np.where(tr["minutes"] < 60, 1, 2))
    full, sub = mcls == 2, mcls == 1
    p = dict(PARAMS, n_jobs=n_jobs)
    pois = dict(p, objective="count:poisson")
    m = {"minutes": XGBClassifier(**p, objective="multi:softprob", num_class=3).fit(X, mcls),
         "goals": XGBRegressor(**pois).fit(X[full], tr.loc[full, "goals_scored"],
                                           base_margin=_offset(tr)[full]),
         "assists": XGBRegressor(**pois).fit(X[full], tr.loc[full, "assists"]),
         "bonus": XGBRegressor(**p).fit(X[full], tr.loc[full, "bonus"])}
    gk = full & (tr["position"] == "GK").to_numpy()
    m["saves"] = XGBRegressor(**p).fit(X[gk], tr.loc[gk, "save_pts"])
    dc = full & (tr["season"] >= "2025-26").to_numpy()
    m["defcon"] = XGBRegressor(**p).fit(X[dc], tr.loc[dc, "defcon_pts"])
    m["sub_ratio"] = {}
    for pos in POSITIONS:
        q = (tr["position"] == pos).to_numpy()
        rg = tr.loc[q & sub, "goals_scored"].mean() / max(tr.loc[q & full, "goals_scored"].mean(), 1e-6)
        ra = tr.loc[q & sub, "assists"].mean() / max(tr.loc[q & full, "assists"].mean(), 1e-6)
        m["sub_ratio"][pos] = (float(np.nan_to_num(rg)), float(np.nan_to_num(ra)))
    m["other"] = tr[tr["minutes"] > 0].groupby("position")["rest"].mean().to_dict()
    return m


def predict_parts(m: dict, rows: pd.DataFrame, season: str) -> pd.DataFrame:
    """Expected points per row split into PARTS, plus p0/p1/p2: the chances of
    no minutes, 1-59 and 60+. The parts add up to the projection."""
    X = design_matrix(rows)
    p0, p1, p2 = m["minutes"].predict_proba(X).T
    pos = rows["position"].to_numpy()
    la = m["assists"].predict(X)
    lg = m["goals"].predict(X, base_margin=_offset(rows))
    rg = np.array([m["sub_ratio"][x][0] for x in pos])
    ra = np.array([m["sub_ratio"][x][1] for x in pos])
    lam = rows["lam_against"].to_numpy(dtype=float)
    k = np.arange(15)
    conceded = np.array([(k // 2 * poisson.pmf(k, x)).sum() for x in lam])
    gkdef = np.isin(pos, ["GK", "DEF"])
    gp = np.array([goal_points(season)[x] for x in pos])
    cs_pts = np.array([CS_PTS[x] for x in pos])
    other = np.array([m["other"].get(x, 0.0) for x in pos])
    bonus = np.clip(m["bonus"].predict(X), 0, None)
    saves = np.where(pos == "GK", np.clip(m["saves"].predict(X), 0, None), 0.0)
    defcon = np.clip(m["defcon"].predict(X), 0, None) if season >= "2025-26" else 0.0
    # Expected points if he plays 60+: the same parts with the minutes risk taken out.
    if60 = (2 + gp * lg + 3 * la + cs_pts * np.exp(-lam) - np.where(gkdef, conceded, 0.0)
            + bonus + saves + defcon + other)
    return pd.DataFrame({
        "appearance": 2 * p2 + p1,
        "goals": gp * lg * (p2 + p1 * rg),
        "assists": 3 * la * (p2 + p1 * ra),
        "clean_sheets": p2 * cs_pts * np.exp(-lam),
        "conceded": -p2 * np.where(gkdef, conceded, 0.0),
        "bonus": p2 * bonus,
        "saves": p2 * saves,
        "defcon": p2 * defcon,
        "other": (p1 + p2) * other,
        "p0": p0, "p1": p1, "p2": p2, "if60": if60,
        # per game if he plays 60+, in football units: goals, assists, bonus, save points, DefCon chance
        "g60": lg, "a60": la, "b60": bonus, "s60": saves, "d60": defcon / 2,
    }, index=rows.index)
