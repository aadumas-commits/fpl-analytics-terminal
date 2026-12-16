"""From FPL and the odds to the one projections table the app reads.

    bootstrap + match history + odds
      -> decision rows: one per player and fixture in the next 8 gameweeks,
         with everything known before the deadline (src/model.py inputs)
      -> model parts (expected points) + simulator (ranges)
      -> data/projections.parquet: one row per player and gameweek

Every run saves its decision rows (data/snapshots/, FPL's own ep_next
included as a benchmark) and the table it served (data/projected/), the last
run before each deadline overwriting earlier ones. Once those fixtures are
played they become training rows, next to the frozen history in
data/train_history.parquet (2024-25 to GW10 of 2026-27, frozen: every
result in eval/DEVLOG.md was measured on these rows), so the model keeps
learning from exactly the inputs it projected from.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import fpl, market, matches, model as M, ranges

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
SNAPSHOTS = DATA / "snapshots"      # decision rows per deadline: the record of what was known
PROJECTED = DATA / "projected"      # the table as served at each deadline, for scoring later
TABLE, META = DATA / "projections.parquet", DATA / "projections.json"
DRAWS = DATA / "draws.npz"          # the simulator's draws: players x gameweeks x 1000, for any set of weeks
MODEL_FILE, RANGES_FILE = MODELS / "model.joblib", MODELS / "ranges.joblib"
HISTORY = DATA / "train_history.parquet"
HORIZON = 8
OUTCOMES = ["minutes", "goals_scored", "assists", "bonus", "save_pts", "defcon_pts", "rest", "total_points"]


def season_of(ts: pd.Timestamp) -> str:
    y = ts.year if ts.month >= 7 else ts.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def previous(season: str) -> str:
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[2:]}"


def log(msg: str) -> None:
    print(f"  {msg}", flush=True)


# ── Data ─────────────────────────────────────────────────────────────────────

def refresh_matches(boot: dict, season: str, fixtures: pd.DataFrame) -> pd.DataFrame:
    """This season's per-match table, refetched only when a fixture has finished since."""
    done = fixtures.loc[fixtures["finished"] | fixtures["finished_provisional"], "id"]
    path = matches.path(season)
    if path.exists():
        cur = matches.load(season)
        if set(done) <= set(cur["fixture"]):
            return cur
    t0 = time.time()
    v = fpl.match_history(boot)
    cur = matches.standardise(v[v["fixture"].isin(done)], season)
    cur.to_parquet(path)
    log(f"match data: {len(cur):,} player-matches through GW{int(cur['GW'].max())} ({time.time() - t0:.0f}s)")
    return cur


def schedule(fixtures: pd.DataFrame, boot: dict, t: int) -> pd.DataFrame:
    """One row per club and fixture in gameweeks t .. t+7."""
    names = {x["id"]: x["name"] for x in boot["teams"]}
    f = fixtures[fixtures["event"].between(t, t + HORIZON - 1)]
    home = pd.DataFrame({"team": f["team_h"].map(names), "opponent": f["team_a"].map(names), "home": 1.0})
    away = pd.DataFrame({"team": f["team_a"].map(names), "opponent": f["team_h"].map(names), "home": 0.0})
    for side in (home, away):
        side["fixture"], side["g"] = f["id"].to_numpy(), f["event"].astype(int).to_numpy()
    return pd.concat([home, away], ignore_index=True)


def decision_rows(season: str, t: int, when: pd.Timestamp, people: pd.DataFrame, cur: pd.DataFrame,
                  sched: pd.DataFrame, mk: market.Market) -> pd.DataFrame:
    """Everything the model needs for each player and fixture, as known at `when`.

    A player with no minutes in his last five matches (injured, suspended,
    dropped) is projected from his form up to his last appearance and marked
    if_fit: whether he plays again is the manager's call, from the news."""
    rows = people.merge(sched, on="team")
    rows["t"], rows["lead"], rows["season"] = t, rows["g"] - t, season
    feats = M.player_features(cur, when)
    out = feats.index[feats["minutes_5"].fillna(0) == 0]
    last = cur[(cur["minutes"] > 0) & cur["name"].isin(out)].groupby("name")["kickoff"].max()
    if len(last):
        upto = cur[cur["name"].isin(last.index)]
        frozen = M.player_features(upto[upto["kickoff"] <= upto["name"].map(last)], when)
        feats.loc[frozen.index] = frozen
    rows = rows.merge(feats, left_on="name", right_index=True, how="left")
    rows["if_fit"] = rows["name"].isin(last.index)
    # The players a backtest is scored on (the "pool"): available,
    # and a regular (30+ minutes a game over his last 3 and 5) or £7m+ or 10%+ owned.
    regular = (rows["minutes_3"] >= 30) & (rows["minutes_5"] >= 30)
    rows["pool"] = (rows["status"] == "a") & (regular | (rows["price"] >= 7) | (rows["ownership"] >= 10))
    rows = M.attach_team(rows, M.team_features(cur, when))
    rows["lr_share"] = rows["name"].map(M.long_run_share(with_previous(season, cur), when))
    lam = [mk.lam(a, b, h, k) for a, b, h, k in zip(rows["team"], rows["opponent"], rows["home"], rows["lead"])]
    rows["lam_for"], rows["lam_against"] = [x[0] for x in lam], [x[1] for x in lam]
    return rows[rows["minutes_5"].notna()].reset_index(drop=True)


def with_previous(season: str, cur: pd.DataFrame) -> pd.DataFrame:
    """This season's matches and last season's, for long-run rates."""
    prev = previous(season)
    return pd.concat([matches.load(prev), cur]) if matches.path(prev).exists() else cur


def add_long_run(rows: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    """lr_share for training rows, as known at each decision (first kickoff of gameweek t)."""
    out = []
    for season, d in rows.groupby("season"):
        this = cur if season == cur["season"].iloc[0] else matches.load(season)
        both = with_previous(season, this)
        first = this.groupby("GW")["kickoff"].min()
        for t, dt in d.groupby("t"):
            out.append(dt.assign(lr_share=dt["player"].map(M.long_run_share(both, first[t]))))
    return pd.concat(out).sort_index()


def training_rows(cur: pd.DataFrame) -> pd.DataFrame:
    """The frozen history plus every saved snapshot whose fixtures have been played."""
    snaps = [pd.read_parquet(p) for p in sorted(SNAPSHOTS.glob("*.parquet"))]
    keep = [c for c in M.FEATURES if not c.startswith("pos_") and c != "lr_share"] + ["player", "team", "position", "season", "t", "g", "pool"] + OUTCOMES
    parts = [pd.read_parquet(HISTORY)]
    if snaps:
        s = pd.concat(snaps, ignore_index=True)
        s = s[~s["if_fit"]].drop(columns=[c for c in OUTCOMES if c in s.columns])
        res = cur[["name", "fixture"] + OUTCOMES]
        s = s.merge(res, on=["name", "fixture"], how="inner").rename(columns={"name": "player"})
        parts.append(s[[c for c in keep if c in s.columns]])
    return add_long_run(pd.concat(parts, ignore_index=True), cur)


# ── Models ───────────────────────────────────────────────────────────────────

def fit_models(season: str, cur: pd.DataFrame, through: int) -> tuple[dict, dict]:
    t0 = time.time()
    train = training_rows(cur)
    m = M.fit(train)
    m["through"] = through
    hist = {s: ranges.history(matches.load(s)) for s in
            (previous(previous(previous(season))), previous(previous(season)), previous(season))
            if matches.path(s).exists()}
    hist[season] = ranges.history(cur)
    g = ranges.fit_globals(list(hist.values()))
    rg = {"globals": g, "through": through}
    for f, obj in ((MODEL_FILE, m), (RANGES_FILE, rg)):
        joblib.dump(obj, f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
    log(f"model refitted on {len(train):,} rows through GW{through} ({time.time() - t0:.0f}s)")
    return m, rg


# ── The table ────────────────────────────────────────────────────────────────

def project(season: str, t: int, rows: pd.DataFrame, m: dict, rg: dict, cur: pd.DataFrame,
            boot: dict) -> pd.DataFrame:
    parts = M.predict_parts(m, rows, season)
    r = pd.concat([rows, parts], axis=1)
    r["xp"] = parts[M.PARTS].sum(axis=1)
    short = {x["name"]: x["short_name"] for x in boot["teams"]}
    r["label"] = [f"{short.get(o, o[:3].upper())} ({'H' if h else 'A'})" for o, h in zip(r["opponent"], r["home"])]
    r["cs"], r["xg"], r["ga"], r["p60"] = np.exp(-r["lam_against"]), r["lam_for"], r["lam_against"], r["p2"]
    played = cur[cur["minutes"] > 0]["minutes"]                  # typical minutes when he plays <60 / 60+
    r["mins"] = r["p1"] * played[played < 60].mean() + r["p2"] * played[played >= 60].mean()
    r["n"] = 1                                                   # fixtures: 2 in a double gameweek
    r["mins60"] = played[played >= 60].mean()
    key = ["element", "g"]
    agg = {c: "sum" for c in ["xp", "if60", "cs", "xg", "ga", "p60", "mins", "n", "mins60",
                              "g60", "a60", "b60", "s60", "d60"] + M.PARTS}
    agg["label"] = " + ".join
    wk = r.groupby(key).agg(agg).reset_index()

    # Ranges: the whole-match simulator, fed the model's own chances of playing.
    prev = previous(season)
    hist = pd.concat([ranges.history(matches.load(prev))] if matches.path(prev).exists() else [], ignore_index=True)
    hist = pd.concat([hist, ranges.history(cur)], ignore_index=True)
    state = ranges.player_state(hist, pd.Timestamp.now(tz="UTC"), rg["globals"])
    sim = r.assign(player=r["element"], gw=r["g"])
    sim = pd.concat([sim, ranges.rates(sim.assign(player=sim["name"]), state, rg["globals"])], axis=1)
    weekly, draws = ranges.simulate_weeks(sim, season, rg["globals"], np.random.default_rng(0), t0=t)
    wk = wk.merge(weekly.rename(columns={"player": "element", "gw": "g"}).drop(columns="team"), on=key, how="left")

    people = rows.drop_duplicates("element").set_index("element")
    info = ["name", "web_name", "team", "position", "price", "ownership", "status", "chance", "news",
            "pen1", "pen2", "fk1", "corner1", "if_fit", "ep_next"]
    wk = wk.join(people[info], on="element")
    wk = wk.join(season_per90(cur), on="element")
    table = wk.rename(columns={"g": "gw"}).sort_values(["gw", "xp"], ascending=[True, False]).reset_index(drop=True)
    return table, draws


def season_per90(cur: pd.DataFrame) -> pd.DataFrame:
    """What each player has actually done this season, per 90 minutes played."""
    g = cur[cur["minutes"] > 0].groupby("element")
    s = g.agg(s_apps=("minutes", "size"), s_starts=("played60", "sum"), s_minutes=("minutes", "sum"),
              xg=("expected_goals", "sum"), xa=("expected_assists", "sum"), pts=("total_points", "sum"))
    per90 = 90 / s["s_minutes"]
    return s.assign(s_xg90=s["xg"] * per90, s_xa90=s["xa"] * per90,
                    s_pts90=s["pts"] * per90)[["s_apps", "s_starts", "s_minutes", "s_xg90", "s_xa90", "s_pts90"]]


def run(force_refit: bool = False) -> pd.DataFrame:
    t0 = time.time()
    boot, fixtures = fpl.bootstrap(), fpl.fixtures()
    nxt = next(e for e in boot["events"] if e["is_next"])
    t, deadline = nxt["id"], pd.Timestamp(nxt["deadline_time"])
    season = season_of(deadline)
    through = max([e["id"] for e in boot["events"] if e["finished"]] or [0])
    log(f"{season}, next deadline GW{t} {deadline:%a %d %b %H:%M} UTC")
    cur = refresh_matches(boot, season, fixtures)
    got = market.refresh(season)
    log(f"odds: {', '.join(got) if got else 'could not refresh, using the files on disk'}")

    m = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None
    rg = joblib.load(RANGES_FILE) if RANGES_FILE.exists() else None
    if force_refit or m is None or rg is None or m.get("through", -1) < through:
        m, rg = fit_models(season, cur, through)

    people = fpl.players(boot)
    mk = market.Market(season, sorted(people["team"].unique()))
    rows = decision_rows(season, t, pd.Timestamp.now(tz="UTC"), people, cur, schedule(fixtures, boot, t), mk)
    SNAPSHOTS.mkdir(exist_ok=True)
    rows.to_parquet(SNAPSHOTS / f"{season}_gw{t:02d}.parquet")

    table, draws = project(season, t, rows, m, rg, cur, boot)
    np.savez_compressed(DRAWS, **draws)              # before the table: the app reloads on the table
    table.to_parquet(TABLE)
    PROJECTED.mkdir(exist_ok=True)
    table.to_parquet(PROJECTED / f"{season}_gw{t:02d}.parquet")
    META.write_text(json.dumps({"season": season, "gw": t, "deadline": deadline.isoformat(),
                                "made": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                "model_through": m["through"], "horizon": HORIZON}, indent=1))
    log(f"projections: {table['element'].nunique()} players x {table['gw'].nunique()} gameweeks "
        f"({time.time() - t0:.0f}s)")
    return table
