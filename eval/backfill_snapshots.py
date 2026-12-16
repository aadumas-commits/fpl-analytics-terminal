#!/usr/bin/env python3
"""One-off: decision rows for 2026-27 GW11-15, the deadlines between the
frozen history (data/train_history.parquet, to GW10) and the first live snapshot.

Built with src/pipeline.decision_rows at each past deadline. Price and
ownership come from each player's last match before it; set-piece order is
today's (the only approximation). Also checks GW10 against the frozen rows.

    python3 eval/backfill_snapshots.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import fpl, market, matches, model as M, pipeline  # noqa: E402

SEASON = "2026-27"
boot, fixtures = fpl.bootstrap(), fpl.fixtures()
cur = matches.load(SEASON)
now = fpl.players(boot)
dl = {e["id"]: pd.Timestamp(e["deadline_time"]) for e in boot["events"]}


def people_at(when):
    last = cur[cur["kickoff"] < when].sort_values("kickoff").groupby("element").tail(1).set_index("element")
    p = now.set_index("element").loc[lambda d: d.index.isin(last.index)].copy()
    p["team"] = last["team"].reindex(p.index)
    p["price"] = last["value"].reindex(p.index) / 10
    p["ownership"] = last["selected"].reindex(p.index) / boot["total_players"] * 100
    return p.reset_index()


def rows_at(t):
    when = dl[t]
    mk = market.Market(SEASON, sorted(now["team"].unique()), when=when)
    mk.own = {}                                   # today's coming-round odds are not that round's
    return pipeline.decision_rows(SEASON, t, when, people_at(when), cur, pipeline.schedule(fixtures, boot, t), mk)


h = pd.read_parquet(pipeline.HISTORY)
old = h[(h.season == SEASON) & (h.t == 10)]
new = rows_at(10)
j = old.merge(new, left_on=["player", "g", "team"], right_on=["name", "g", "team"], suffixes=("_o", "_n"))
print(f"GW10 check: {len(j):,} of {len(old):,} frozen rows matched")
for c in ["minutes_5", "expected_goals_10", "bps_3", "team_xg_5", "opp_ga_10", "price", "ownership", "lam_for",
          "lam_against", "pen1"]:
    a, b = j[c + "_o"].astype(float), j[c + "_n"].astype(float)
    ok = np.isclose(a, b, rtol=0.03, atol=0.02, equal_nan=True).mean()
    print(f"  {c:18s} agree {ok:6.1%}   corr {a.corr(b):.3f}")
pipeline.SNAPSHOTS.mkdir(exist_ok=True)
for t in range(11, 16):
    r = rows_at(t)
    r.to_parquet(pipeline.SNAPSHOTS / f"{SEASON}_gw{t:02d}.parquet")
    print(f"GW{t}: {len(r):,} rows, {r['element'].nunique()} players")
