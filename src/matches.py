"""The per-match table: one row per player and fixture played, every season alike.

Everything else is computed from it: the model's inputs (player and team
form), the training targets (the points breakdown) and the range simulator's
player state. Past seasons come from vaastav's merged_gw.csv, the current one
from the FPL API (src/fpl.py); both have the same FPL fields.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
POSITIONS = ["GK", "DEF", "MID", "FWD"]
CS_PTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
NUMERIC = ["minutes", "goals_scored", "assists", "expected_goals", "expected_assists", "bonus", "bps",
           "saves", "defensive_contribution", "influence", "creativity", "threat", "total_points",
           "yellow_cards", "red_cards", "goals_conceded", "clean_sheets", "own_goals", "penalties_missed",
           "penalties_saved", "value", "selected", "starts", "team_h_score", "team_a_score"]


def goal_points(season: str) -> dict:
    return {"GK": 10 if season >= "2025-26" else 6, "DEF": 6, "MID": 5, "FWD": 4}


def path(season: str) -> Path:
    return DATA / f"matches_{season.replace('-', '_')}.parquet"


def load(season: str) -> pd.DataFrame:
    return pd.read_parquet(path(season))


def standardise(v: pd.DataFrame, season: str) -> pd.DataFrame:
    """Raw FPL per-match rows (needs name, position, team, opponent, fixture,
    was_home, kickoff_time, GW and the FPL stats) to the table."""
    v = v.copy()
    v["position"] = v["position"].replace({"GKP": "GK"})
    v = v[v["position"].isin(POSITIONS)]            # 2024-25 lists assistant managers ("AM")
    v = v.drop_duplicates(["element", "fixture"])   # vaastav 2025-26 lists two players twice
    for c in NUMERIC:
        v[c] = pd.to_numeric(v[c], errors="coerce") if c in v.columns else np.nan
    v["kickoff"] = pd.to_datetime(v["kickoff_time"], utc=True)
    v["was_home"] = v["was_home"].astype(str).str.lower().isin(["true", "1", "1.0"])
    v["gf"] = np.where(v["was_home"], v["team_h_score"], v["team_a_score"])
    v["ga"] = np.where(v["was_home"], v["team_a_score"], v["team_h_score"])
    v["played60"] = (v["minutes"] >= 60).astype(float)
    pos = v["position"]
    if season >= "2025-26":
        thr = pos.map({"DEF": 10, "MID": 12, "FWD": 12}).fillna(999)
        v["defcon_pts"] = ((v["defensive_contribution"] >= thr) & (v["minutes"] > 0)).astype(int) * 2
    else:
        v["defcon_pts"] = 0
    v["app_pts"] = np.where(v["minutes"] >= 60, 2, np.where(v["minutes"] > 0, 1, 0))
    v["goal_pts"] = v["goals_scored"] * pos.map(goal_points(season))
    v["assist_pts"] = v["assists"] * 3
    v["cs_pts"] = v["clean_sheets"] * pos.map(CS_PTS)
    v["gc_pts"] = np.where(pos.isin(["GK", "DEF"]), -(v["goals_conceded"] // 2), 0)
    v["save_pts"] = v["saves"] // 3
    v["rest"] = v["total_points"] - v[["app_pts", "goal_pts", "assist_pts", "cs_pts", "gc_pts", "bonus",
                                       "save_pts", "defcon_pts"]].sum(axis=1)
    v["season"] = season
    keep = (["element", "name", "position", "team", "opponent", "fixture", "GW", "kickoff", "was_home",
             "gf", "ga", "played60", "defcon_pts", "app_pts", "goal_pts", "assist_pts", "cs_pts", "gc_pts",
             "save_pts", "rest", "season"] + NUMERIC)
    return v[keep].sort_values("kickoff").reset_index(drop=True)


def from_vaastav(merged_gw_csv: str | Path, teams_csv: str | Path, season: str) -> pd.DataFrame:
    v = pd.read_csv(merged_gw_csv, low_memory=False)
    teams = pd.read_csv(teams_csv)
    v["opponent"] = v["opponent_team"].map(dict(zip(teams["id"], teams["name"])))
    return standardise(v, season)
