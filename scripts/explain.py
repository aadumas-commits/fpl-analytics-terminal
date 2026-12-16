#!/usr/bin/env python3
"""Why is a player projected where he is? The parts per gameweek and the inputs behind them.

    python3 scripts/explain.py Haaland
    python3 scripts/explain.py "Bruno G." --gws 3
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd  # noqa: E402

from src.model import PARTS  # noqa: E402
from src.pipeline import META, SNAPSHOTS, TABLE  # noqa: E402

INPUTS = ["lr_share", "minutes_3", "minutes_5", "minutes_38", "expected_goals_5", "expected_goals_38", "goals_scored_38",
          "expected_assists_5", "bps_5", "defensive_contribution_5", "price", "ownership", "pen1", "fk1", "corner1"]

args = sys.argv[1:]
gws = int(args[args.index("--gws") + 1]) if "--gws" in args else 5
query = next(a for a in args if not a.startswith("--") and not a.isdigit()).lower()
meta = json.loads(META.read_text())
t = pd.read_parquet(TABLE)
hit = t[t["web_name"].str.lower().eq(query) | t["name"].str.lower().str.contains(query, regex=False)]
if hit.empty:
    sys.exit(f"no player matching {query!r}")
el = hit["element"].iloc[0]
p = t[(t["element"] == el) & (t["gw"] < meta["gw"] + gws)].set_index("gw")
r = p.iloc[0]
print(f"{r['name']} ({r['web_name']}) · {r['team']} {r['position']} · £{r['price']:.1f}m · {r['ownership']:.1f}% · "
      f"status {r['status']}{' · if fit' if r['if_fit'] else ''}{' · ' + r['news'] if r['news'] else ''}")
cols = ["label", "xp", "p60", "cs", "xg"] + PARTS + ["p_blank", "p_haul", "q10", "q90"]
print(p[cols].round(2).to_string())
s = pd.read_parquet(SNAPSHOTS / f"{meta['season']}_gw{meta['gw']:02d}.parquet")
print("\nInputs (lr_share: his long-run share of his club's chances; the rest: means over his last N matches):")
print(s[s["element"] == el].iloc[0][INPUTS].to_string())
