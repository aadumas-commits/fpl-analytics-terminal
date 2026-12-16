#!/usr/bin/env python3
"""Is a change to the model better? Each season held out in turn.

    python3 eval/backtest.py                 # the current model, per season
    python3 eval/backtest.py --without team  # paired test: drop inputs starting with "team_"/"opp_"

From Python, compare(fit_a, fit_b) scores any two (train -> predict) pairs
on the same rows. Scored on the decision pool as eval/forecast_eval.py
implemented it: available at the deadline, and a regular (30+ minutes a game
over his last 3 and 5) or priced £7m+ or owned by 10%+.
Next GW and 5 GW: mean per-deadline Spearman correlation between projected and
actual points; differences with a 95% range from resampling whole deadlines.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import matches, model as M, pipeline  # noqa: E402

RNG = np.random.default_rng(7)


def rows() -> pd.DataFrame:
    r = pipeline.training_rows(matches.load(pipeline.season_of(pd.Timestamp.now())))
    return r[r["total_points"].notna()]


def default(features=None):
    def fit(train):
        old = list(M.FEATURES)
        if features is not None:
            M.FEATURES[:] = features
        m = M.fit(train)
        feats = list(M.FEATURES)
        M.FEATURES[:] = old

        def predict(test):
            M.FEATURES[:] = feats
            try:
                return M.predict_parts(m, test, test["season"].iloc[0])[M.PARTS].sum(axis=1).to_numpy()
            finally:
                M.FEATURES[:] = old
        return predict
    return fit


def score(d: pd.DataFrame, col: str):
    d0 = d[d["lead"] == 0].groupby(["season", "t", "player"])[[col, "total_points"]].sum().reset_index()
    r1 = d0.groupby(["season", "t"]).apply(lambda g: g[col].corr(g["total_points"], method="spearman"))
    tot = d[d["lead"] < 5].groupby(["season", "t", "player"]).agg(P=(col, "sum"), a=("total_points", "sum"),
                                                                   n=("lead", "nunique")).reset_index()
    r5 = tot[tot["n"] == 5].groupby(["season", "t"]).apply(lambda g: g["P"].corr(g["a"], method="spearman"))
    return r1, r5


def ci(x: pd.Series) -> str:
    x = x.dropna().to_numpy()
    b = RNG.choice(x, (4000, len(x))).mean(1)
    return f"{x.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]"


def compare(fit_a, fit_b=None, seasons=("2024-25", "2025-26", "2026-27")):
    r = rows()
    out = []
    for s in seasons:
        train, test = r[r["season"] != s], r[r["season"] == s].copy()
        test["A"] = fit_a(train)(test)
        if fit_b:
            test["B"] = fit_b(train)(test)
        out.append(test[test["pool"]])
    d = pd.concat(out)
    a1, a5 = score(d, "A")
    for s in seasons:
        line = f"{s}: next GW {a1[s].mean():.3f}  5 GW {a5[s].mean():.3f}"
        if fit_b:
            b1, b5 = score(d, "B")
            line += f"  | B {b1[s].mean():.3f} / {b5[s].mean():.3f}  B-A next GW {ci(b1[s] - a1[s])}  5 GW {ci(b5[s] - a5[s])}"
        print(line, flush=True)


if __name__ == "__main__":
    if "--without" in sys.argv:
        pre = sys.argv[sys.argv.index("--without") + 1]
        pref = ("team_", "opp_") if pre == "team" else (pre,)
        compare(default(), default([f for f in M.FEATURES if not f.startswith(pref)]))
    else:
        compare(default())
