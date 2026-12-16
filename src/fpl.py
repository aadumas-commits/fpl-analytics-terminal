"""The FPL API: everything the update needs, nothing more."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

API = "https://fantasy.premierleague.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0 (FPL Analytics Terminal)"}
POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def get(path: str, retries: int = 3) -> dict | list:
    for attempt in range(retries):
        try:
            r = requests.get(f"{API}/{path}", headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def bootstrap() -> dict:
    return get("bootstrap-static/")


def fixtures() -> pd.DataFrame:
    return pd.DataFrame(get("fixtures/"))


def full_name(e: dict) -> str:
    return f"{e['first_name']} {e['second_name']}".strip()


def players(boot: dict) -> pd.DataFrame:
    """One row per player in the game now."""
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    rows = [{"element": e["id"], "name": full_name(e), "web_name": e["web_name"],
             "team": teams[e["team"]], "position": POSITION[e["element_type"]],
             "price": e["now_cost"] / 10, "ownership": float(e["selected_by_percent"]),
             "status": e["status"], "chance": e["chance_of_playing_next_round"], "news": e["news"],
             "ep_next": float(e["ep_next"] or 0),
             "pen1": int(e.get("penalties_order") == 1), "pen2": int(e.get("penalties_order") == 2),
             "fk1": int(e.get("direct_freekicks_order") == 1),
             "corner1": int(e.get("corners_and_indirect_freekicks_order") == 1)}
            for e in boot["elements"]]
    return pd.DataFrame(rows)


def match_history(boot: dict) -> pd.DataFrame:
    """Every player's per-match rows this season (element-summary, in parallel)."""
    p = players(boot).set_index("element")

    def one(el: int) -> list[dict]:
        h = get(f"element-summary/{el}/")["history"]
        return [dict(r, name=p.at[el, "name"], position=p.at[el, "position"]) for r in h]

    with ThreadPoolExecutor(16) as ex:
        rows = [r for chunk in ex.map(one, p.index) for r in chunk]
    v = pd.DataFrame(rows)
    teams = {t["id"]: t["name"] for t in boot["teams"]}
    fx = fixtures().set_index("id")
    v["team"] = [teams[fx.at[f, "team_h"] if h else fx.at[f, "team_a"]] for f, h in zip(v["fixture"], v["was_home"])]
    v["opponent"] = v["opponent_team"].map(teams)
    v["GW"] = v["round"]
    return v


def squad(team_id: int, gw: int) -> list[int]:
    """Element ids of a manager's 15 for the latest gameweek with picks."""
    for g in (gw, gw - 1):
        try:
            return [p["element"] for p in get(f"entry/{team_id}/event/{g}/picks/")["picks"]]
        except requests.HTTPError:
            continue
    return []


def selling_prices(team_id: int, ids: list[int], now: dict[int, float]) -> dict[int, float]:
    """What FPL pays you for each player in your squad: the purchase price plus
    half of any rise, rounded down to £0.1m (all of a fall). `now`: current
    prices. Purchase price is the latest transfer in, ignoring Free Hit weeks
    (the squad reverts); players kept since your first gameweek cost their
    price that gameweek."""
    freehit = {c["event"] for c in get(f"entry/{team_id}/history/")["chips"] if c["name"] == "freehit"}
    bought: dict[int, float] = {}
    for t in sorted(get(f"entry/{team_id}/transfers/"), key=lambda t: t["time"]):
        if t["event"] not in freehit:
            bought[t["element_in"]] = t["element_in_cost"] / 10
    first = get(f"entry/{team_id}/")["started_event"]
    out = {}
    for e in ids:
        if e not in bought:
            hist = get(f"element-summary/{e}/")["history"]
            start = [h["value"] for h in hist if h["round"] == first]
            bought[e] = (start[0] if start else hist[0]["value"]) / 10 if hist else now[e]
        buy, cur = round(bought[e] * 10), round(now[e] * 10)
        out[e] = (buy + (cur - buy) // 2 if cur > buy else cur) / 10
    return out
