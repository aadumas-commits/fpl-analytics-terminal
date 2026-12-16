"""The whole-match simulator behind the app's ranges."""
import numpy as np
import pandas as pd

from src import ranges


def _globals():
    pr = {p: (np.log(0.1), 0.0, 5.0) for p in ranges.POS}
    beta_cols = ["i_1_DEF_2", "i_1_FWD_2", "g_DEF", "g_FWD", "cs_DEF", "cs_FWD", "a", "gc_DEF", "sv"]
    return {"prior_xg": pr, "prior_xa": pr, "q_assist": 0.9, "min_cls": {1: 25.0, 2: 85.0},
            "kappa0": 2.0, "kappa_alpha": 50.0, "dc": {p: (1.0, 4.0) for p in ranges.POS},
            "bps_cols": beta_cols, "bps_beta": np.array([10, 10, 12, 24, 12, 0, 9, -2, 2.0]),
            "bps_sd": {p: 5.0 for p in ranges.POS}, "other": {p: 0.0 for p in ranges.POS}}


def _rows(lam_a, lam_b):
    rows = []
    for team, opp, lam_for, lam_ag in (("A", "B", lam_a, lam_b), ("B", "A", lam_b, lam_a)):
        for i, pos in enumerate(["DEF", "DEF", "FWD"]):
            rows.append({"player": f"{team}{i}", "team": team, "opponent": opp, "gw": 1, "position": pos,
                         "p0": 0.0, "p1": 0.0, "lam_for": lam_for, "lam_against": lam_ag,
                         "sh_xg": 0.05 if pos == "DEF" else 0.4, "sh_xa": 0.1, "kappa": 1.0, "dc": 0.2, "res": 0.0})
    return pd.DataFrame(rows)


def test_bonus_and_clean_sheets_are_joint():
    g = _globals()
    fr = _rows(2.0, 0.3)
    pts = ranges.simulate_fixture(fr, "2026-27", g, np.random.default_rng(1), D=4000)
    assert pts.shape == (6, 4000)
    # Team A concedes from B's 0.3: its defenders share every clean sheet, draw by draw.
    a_def = pts[:2]
    assert np.mean(a_def[0] >= 6) > 0.5
    cs0, cs1 = a_def[0] >= 6, a_def[1] >= 6
    assert np.corrcoef(cs0, cs1)[0, 1] > 0.5
    # The striker of the side expected to score 2.0 hauls far more often than the other one.
    assert np.mean(pts[2] >= 10) > 3 * np.mean(pts[5] >= 10)


def test_simulate_weeks_summaries():
    g = _globals()
    R = pd.concat([_rows(1.5, 1.0), _rows(1.0, 1.5).assign(gw=2)], ignore_index=True)
    weekly, draws = ranges.simulate_weeks(R, "2026-27", g, np.random.default_rng(0), t0=1, D=2000)
    assert len(weekly) == 12 and draws["pts"].shape == (6, 2, 2000)
    assert ((weekly["q10"] <= weekly["q90"]) & weekly["p_haul"].between(0, 1)).all()
    one, two = ranges.total_range(draws, [1]), ranges.total_range(draws, [1, 2])
    w1 = weekly[weekly["gw"] == 1].set_index("player")
    assert np.allclose(one["q90_total"], w1.loc[one.index, "q90"])       # one week: the weekly range
    w = weekly.groupby("player")["q90"].sum()
    # An 80% range of a two-week total is narrower than the two weekly ranges stacked.
    assert (two["q90_total"] <= w.loc[two.index] + 1e-9).all() and (two["q10_total"] >= one["q10_total"]).all()
    assert np.allclose(ranges.total_range(draws, [2])["q90_total"], weekly[weekly["gw"] == 2].set_index("player").loc[one.index, "q90"])
