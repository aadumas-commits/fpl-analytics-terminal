"""
tiers.py — group players whose projections are within noise of each other.

How often the player with the higher projected total over h weeks actually
outscores the other was measured on past seasons (eval/tiers.py,
eval/DEVLOG.md): P(win) = Φ(gap / σ_h), with σ_h growing with the horizon.
A 61% edge needs about 0.95 points over one week, 2.0 over three, 3.0 over
five and 4.2 over eight.

Within a position, sorted by projected total, a new tier starts at the first
player the current tier's leader beats at least 61% of the time (the owner's
choice, 2026-12-12; the line is `threshold` in models/tiers.json). Inside a
tier the order is close to a coin flip. Calibrated from 50% to 75%; above
80% the measured chances run lower than the formula, so they are shown as
"80%+".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

PARAMS_FILE = Path(__file__).resolve().parents[1] / "models" / "tiers.json"
SHOW_CAP = 0.80


def load(path: str | Path = PARAMS_FILE) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def win_prob(gap, h: int, params: dict):
    """P(the player projected `gap` points higher over h weeks outscores the other)."""
    sig = params["sigma"][min(max(int(h), 1), len(params["sigma"])) - 1]
    return norm.cdf(np.asarray(gap, dtype=float) / sig)


def assign(values: pd.Series, h: int, params: dict) -> pd.DataFrame:
    """Tiers for one position. `values`: projected totals over h weeks.

    Returns tier (1 = best), p_leader (the chance the tier's leader outscores
    the player), and for the first player of each new tier, break_from (the
    previous tier's leader) and break_p (the chance that leader outscores him,
    the edge that opened the tier)."""
    v = values.dropna().sort_values(ascending=False)
    tier, leader, leader_val = 1, None, None
    rows = {}
    thr = params.get("threshold", 0.61)
    for name, x in v.items():
        brk_from, brk_p = None, np.nan
        if leader is None:
            leader, leader_val = name, x
        p = float(win_prob(leader_val - x, h, params))
        if p >= thr:
            tier += 1
            brk_from, brk_p = leader, p
            leader, leader_val, p = name, x, 0.5
        rows[name] = (tier, p, brk_from, brk_p)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["tier", "p_leader", "break_from", "break_p"])


def label(p: float) -> str:
    """A win chance for display: rounded, and capped where calibration stops holding."""
    if p is None or np.isnan(p):
        return ""
    return "80%+" if p > SHOW_CAP else f"{p:.0%}"
