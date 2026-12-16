"""Tiers: players within noise of each other share a tier."""
import numpy as np
import pandas as pd

from src import tiers

P = {"sigma": [3.4, 5.2, 7.1, 8.9, 10.7, 12.2, 13.5, 14.8], "threshold": 0.65}


def test_win_prob_symmetry_and_horizon():
    assert np.isclose(tiers.win_prob(0.0, 3, P), 0.5)
    assert tiers.win_prob(3.0, 1, P) > tiers.win_prob(3.0, 5, P) > 0.5   # same gap, more noise further out


def test_assign_breaks_on_real_gaps():
    v = pd.Series({"A": 30.0, "B": 22.0, "C": 21.8, "D": 21.5, "E": 14.0})
    t = tiers.assign(v, 5, P)["tier"]
    assert t["A"] == 1 and t["B"] == t["C"] == t["D"] == 2 and t["E"] == 3


def test_label_caps_the_uncalibrated_tail():
    assert tiers.label(0.93) == "80%+" and tiers.label(0.612) == "61%"
