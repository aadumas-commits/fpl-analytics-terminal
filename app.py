"""FPL Analytics Terminal: your squad, who could replace each player, and who is really better.

Reads data/projections.parquet (written by scripts/update.py, which `fpl`
runs before opening this) and nothing else, apart from the squad of whichever
FPL manager ID is pasted in.
"""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import board, fpl, ranges, tiers
from src.matches import CS_PTS, goal_points
from src.model import PARTS
from src.pipeline import DATA, DRAWS, META, TABLE

# The last ID pasted in, so the app opens on that squad next time (not in git; tests point it elsewhere).
TEAM_FILE = Path(os.environ.get("FPL_TEAM_FILE", DATA / "team_id.txt"))
POSITIONS = ["GK", "DEF", "MID", "FWD"]
MIN_STARTS = 3      # "If they start" needs this many 60+ games this season: below it the number is mostly guesswork
FLAGS = {"i": "injured", "d": "doubtful", "s": "suspended", "u": "unavailable", "n": "ineligible"}

st.set_page_config(page_title="FPL Analytics Terminal", layout="wide")
st.markdown("""<style>
:root { --bg:#000; --surface:#0E0E10; --surface-2:#16171A; --line:#2A2B2E; --line-dim:#191A1C; --ink:#E8E8E8;
  --ink-dim:#9A9A9A; --ink-faint:#5A5A5A; --green:#00FF87; --green-dim:#16C47F; --warn:#FFB020;
  --mono: JetBrainsMono, ui-monospace, Menlo, monospace; }
html, body, .stApp { font-family: var(--mono) !important; font-feature-settings: "tnum" 1 !important; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }
/* Streamlit's toolbar strip spans the top of the page and swallowed clicks on the gameweek buttons. */
[data-testid="stHeader"], [data-testid="stToolbar"] { pointer-events: none !important; }
[data-testid="stHeader"] button, [data-testid="stToolbar"] button { pointer-events: auto !important; }
[data-testid="stMainBlockContainer"] { padding: 1rem 1.5rem 3rem 1.5rem !important; max-width: 1280px !important; }
.top { display: flex; align-items: baseline; gap: 14px; font-size: 0.8rem; color: var(--ink-dim); margin-bottom: 2px; }
.top b { color: var(--bg); background: var(--green); padding: 2px 8px; letter-spacing: 0.2em; }
.note { font-size: 0.72rem; color: var(--ink-faint); }
.fx { font-family: var(--mono); font-size: 0.74rem; border-collapse: collapse; width: 100%; }
.fx th { color: var(--ink-faint); font-weight: 400; text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line); }
.fx th:first-child, .fx td:first-child { text-align: left; color: var(--ink); }
.fx td { text-align: right; padding: 3px 6px; border-bottom: 1px solid var(--line-dim); color: var(--ink); white-space: nowrap; }
.fx td.t { font-weight: 700; }
</style>""", unsafe_allow_html=True)


# ── Data ─────────────────────────────────────────────────────────────────────

@st.cache_data
def load(stamp: float) -> tuple[pd.DataFrame, dict]:
    return pd.read_parquet(TABLE), json.loads(META.read_text())


@st.cache_data
def total_range(stamp: float, gws: tuple[int, ...]) -> pd.DataFrame:
    with np.load(DRAWS) as d:
        return ranges.total_range({k: d[k] for k in d.files}, list(gws))


@st.cache_data(ttl=600)
def my_squad(team_id: int, gw: int) -> tuple[list[int], float]:
    for g in (gw, gw - 1):
        try:
            d = fpl.get(f"entry/{team_id}/event/{g}/picks/")
            return [p["element"] for p in d["picks"]], d["entry_history"]["bank"] / 10
        except Exception:
            continue
    return [], 0.0


def parse_team_id(text: str) -> int | None:
    """An FPL manager ID from the bare number or any FPL link that has entry/<id> in it."""
    text = (text or "").strip()
    m = re.search(r"entry/(\d+)", text) or re.fullmatch(r"(\d+)", text)
    return int(m.group(1)) if m else None


def saved_team_id() -> str:
    try:
        return TEAM_FILE.read_text().strip()
    except OSError:
        return ""


@st.cache_data(ttl=600)
def selling(team_id: int, ids: tuple[int, ...], now: tuple[float, ...]) -> dict[int, float]:
    try:
        return fpl.selling_prices(team_id, list(ids), dict(zip(ids, now)))
    except Exception:
        return dict(zip(ids, now))            # FPL unreachable: fall back to current prices


@st.cache_data
def short_names() -> dict:
    return {t["name"]: t["short_name"] for t in fpl.bootstrap()["teams"]}


def wide(t: pd.DataFrame, gws: list[int], season: str) -> pd.DataFrame:
    """One row per player over the chosen gameweeks, in the shape board.py reads."""
    w = t[t["gw"].isin(gws)]
    info = t.drop_duplicates("element").set_index("element")
    out = info[["name", "web_name", "team", "position", "price", "ownership", "status", "news", "if_fit", "ep_next",
                "s_apps", "s_starts", "s_minutes", "s_xg90", "s_xa90", "s_pts90",
                "pen1", "pen2", "fk1", "corner1"]].copy()
    out = out.join(total_range(TABLE.stat().st_mtime, tuple(gws)))
    for col, src in (("xPts", "xp"), ("start", "if60"), ("fx", "label"), ("cs", "cs"), ("xg", "xg"), ("p60", "p60"),
                     ("p_blank", "p_blank"), ("p_haul", "p_haul")):
        p = w.pivot_table(index="element", columns="gw", values=src, aggfunc="first")
        for g in gws:
            out[f"{col}_{g}"] = p[g] if g in p.columns else (0.0 if col == "xPts" else None)
    out["xPts_total"] = out[[f"xPts_{g}" for g in gws]].fillna(0).sum(axis=1)
    out["start_total"] = out[[f"start_{g}" for g in gws]].fillna(0).sum(axis=1)
    # Per game, in football units: the model's points parts divided by what each event scores.
    s = w.groupby("element")[PARTS + ["mins", "n", "ga", "if60", "mins60", "g60", "a60", "b60", "s60", "d60",
                                       "cs"]].sum()
    n = s["n"].where(s["n"] > 0)
    pos = out["position"].reindex(s.index)
    gp = pos.map(goal_points(season))
    cs = pos.map(CS_PTS).replace(0, np.nan)
    out["pg_minutes"] = s["mins"] / n
    out["pg_goals"] = s["goals"] / gp / n
    out["pg_assists"] = s["assists"] / 3 / n
    out["pg_clean_sheet"] = s["clean_sheets"] / cs / n
    out["pg_team_concedes"] = (s["ga"] / n).where(pos.isin(["GK", "DEF"]))
    out["pg_bonus"] = s["bonus"] / n
    out["pg_saves"] = (s["saves"] / n).where(pos == "GK")         # points: 1 per 3 saves, rounded down
    out["pg_defcon"] = s["defcon"] / 2 / n
    out["pg_points"] = s[PARTS].sum(axis=1) / n
    # The same per game if he plays 60+ (if_starts swaps these in).
    out["st_minutes"] = s["mins60"] / n
    out["st_goals"], out["st_assists"] = s["g60"] / n, s["a60"] / n
    out["st_clean_sheet"] = (s["cs"] / n).where(pos.map(CS_PTS) > 0)
    out["st_team_concedes"] = out["pg_team_concedes"]
    out["st_bonus"], out["st_defcon"] = s["b60"] / n, s["d60"] / n
    out["st_saves"] = (s["s60"] / n).where(pos == "GK")
    out["st_points"] = s["if60"] / n
    out["flag"] = [("if fit · " if f else "") + FLAGS.get(s, "") if (f or s in FLAGS) else ""
                   for f, s in zip(out["if_fit"], out["status"])]
    out["flag"] = out["flag"].str.rstrip(" ·")
    out["player"] = out.index
    return out


def if_starts(d: pd.DataFrame | pd.Series, gws: list[int]):
    """The same player(s) assuming he plays 60+ every game: points if he starts, no minutes risk.
    The ranges are simulated with his expected minutes, so they are dropped here."""
    d = d.copy()
    for g in gws:
        d[f"xPts_{g}"] = d[f"start_{g}"]
        d[f"p60_{g}"] = np.where(pd.isna(d[f"start_{g}"]), np.nan, 1.0)
        d[f"p_haul_{g}"] = d[f"p_blank_{g}"] = np.nan
    d["xPts_total"] = d["start_total"]
    for k in ("minutes", "goals", "assists", "clean_sheet", "team_concedes", "bonus", "saves", "defcon", "points"):
        d[f"pg_{k}"] = d[f"st_{k}"]
    d["q10_total"] = d["q90_total"] = np.nan
    return d


def per90(r: pd.Series) -> str:
    """His season so far, per 90 minutes played."""
    if pd.isna(r.get("s_minutes")):
        return f"{html.escape(r['web_name'])}: no minutes this season"
    return (f"{html.escape(r['web_name'])} this season: {r['s_minutes']:.0f} minutes, {r['s_apps']:.0f} games, "
            f"{r['s_starts']:.0f} of them 60+ · per 90: {r['s_xg90']:.2f} xG, {r['s_xa90']:.2f} xA, "
            f"{r['s_pts90']:.1f} points")


def tiered(df: pd.DataFrame, h: int, params: dict) -> pd.DataFrame:
    """Tiers within each position, over all players of that position."""
    parts = []
    for pos, g in df.groupby("position"):
        parts.append(g.join(tiers.assign(g["xPts_total"], h, params)))
    return pd.concat(parts).sort_values("xPts_total", ascending=False)


def verdict(p: float) -> str:
    return ("a coin flip" if p < 0.55 else "a slight lean" if p < 0.61 else "a real edge" if p < 0.75
            else "a strong edge")


def compare(a: pd.Series, b: pd.Series, gws: list[int], span: str, params: dict) -> None:
    hi, lo = (a, b) if a["xPts_total"] >= b["xPts_total"] else (b, a)
    p = float(tiers.win_prob(hi["xPts_total"] - lo["xPts_total"], len(gws), params))
    st.markdown(board.xy_card(hi["web_name"], hi["xPts_total"], lo["web_name"], lo["xPts_total"], p, span,
                              verdict(p), tiers.label) + board.matchup(hi, lo, gws, span), unsafe_allow_html=True)


def label(r: pd.Series, short: dict) -> str:
    return f"{r['web_name']} · {short.get(r['team'], r['team'][:3])} · {r['position']} · £{r['price']:.1f}"


def benchmark(df: pd.DataFrame, me: pd.Series, gws: list[int], n: int = 8) -> pd.Series | None:
    """The average of the n regulars at his position closest to him in price:
    available, and expected to play 60+ minutes most weeks."""
    p60 = df[[f"p60_{g}" for g in gws]].mean(axis=1)
    peers = df[(df["position"] == me["position"]) & (df.index != me.name) & (df["status"] == "a") & (p60 >= 0.6)]
    near = peers.loc[(peers["price"] - me["price"]).abs().sort_values(kind="stable").index[:n]]
    if near.empty:
        return None
    row = near.select_dtypes("number").mean()
    row["web_name"] = f"Typical {me['position']}"
    row["about"] = (f"Typical {me['position']}: the average of the {len(near)} regulars at his position closest "
                    f"to him in price (£{near['price'].min():.1f}–{near['price'].max():.1f}m)")
    row["position"] = me["position"]
    for g in gws:
        row[f"fx_{g}"] = f"avg of {len(near)}"
    for c in ("pen1", "pen2", "fk1", "corner1"):
        row[c] = 0
    return row


# ── Page ─────────────────────────────────────────────────────────────────────

if not TABLE.exists():
    st.error("No projections yet. Run `python3 scripts/update.py`.")
    st.stop()
table, meta = load(TABLE.stat().st_mtime)
params = tiers.load()
short = short_names()
t0 = int(meta["gw"])
season = meta["season"]
deadline = pd.Timestamp(meta["deadline"]).tz_convert("Europe/London")

top, ctl = st.columns([3, 2])
top.markdown(f'<div class="top"><b>FPL ANALYTICS TERMINAL</b> GW{t0} · deadline {deadline:%a %d %b %H:%M} · '
             f'model through GW{meta["model_through"]}</div>', unsafe_allow_html=True)
# The chosen gameweeks and page live in the address bar too, so a refresh or an app restart keeps them.
qp = st.query_params
ahead = list(range(t0, t0 + int(meta["horizon"])))
if "gws" not in st.session_state:        # once per session: a default that changes between runs drops clicks
    st.session_state["gws"] = [int(v) for v in qp.get_all("gw") if v.isdigit() and int(v) in ahead] or ahead[:5]
gws = sorted(ctl.segmented_control("Gameweeks", ahead, selection_mode="multi", key="gws",
                                   label_visibility="collapsed", format_func=lambda g: f"GW{g}") or ahead[:5])
qp["gw"] = [str(g) for g in gws]
h = len(gws)
span = board.span_of(gws)
df = tiered(wide(table, gws, season), h, params)

# A remembered switch, not st.tabs: tabs jump back to the first one whenever the page redraws.
PAGES = ["Squad", "Players", "Compare", "Fixtures"]
if "page" not in st.session_state:
    st.session_state["page"] = qp.get("page") if qp.get("page") in PAGES else "Squad"
page = st.segmented_control("Page", PAGES, key="page", label_visibility="collapsed") or "Squad"
qp["page"] = page

if page == "Squad":
    # Whose squad: the ID in the address bar, else the last one pasted in on this machine, else ask.
    if "team" not in st.session_state:
        st.session_state["team"] = qp.get("team") or saved_team_id()
    raw = st.text_input("FPL manager ID", key="team", placeholder="Paste an FPL manager ID or a link to a team page",
                        help="The number in fantasy.premierleague.com/entry/<ID>/event/<GW>. "
                             "On the FPL site: Points, then copy the link.")
    team_id = parse_team_id(raw)
    if team_id is None:
        if raw.strip():
            st.warning("That is not an FPL manager ID. Paste the number, or a link with entry/<ID> in it.")
        else:
            st.info("Paste an FPL manager ID above to see that squad.")
        st.stop()
    ids, bank = my_squad(team_id, t0)
    mine = df[df.index.isin(ids)]
    missing = [i for i in ids if i not in df.index]
    if not ids:
        st.warning(f"FPL has no squad for manager ID {team_id}, or FPL is unreachable.")
    else:
        qp["team"] = str(team_id)              # only remember an ID that loaded a squad
        if saved_team_id() != str(team_id):
            TEAM_FILE.write_text(f"{team_id}\n")
        sell = selling(team_id, tuple(mine.index), tuple(mine["price"]))
        st.markdown(f'<div class="note">Projected {mine["xPts_total"].sum():.0f} points over {span} for your 15 · '
                    f'£{bank:.1f}m in the bank · £{sum(sell.values()) + bank:.1f}m if you sold everyone · '
                    f'players in the same tier of a position are within noise of each other</div>', unsafe_allow_html=True)
        top = float(mine[["xPts_total", "q90_total"]].max().max())
        names = {"GK": "Goalkeepers", "DEF": "Defenders", "MID": "Midfielders", "FWD": "Forwards"}
        first = True
        for pos in POSITIONS:
            g = mine[mine["position"] == pos].sort_values("xPts_total", ascending=False)
            if len(g):
                st.markdown(board.board(g, gws, short, tiers.label, flat=names[pos], top=top, header=first),
                            unsafe_allow_html=True)
                first = False
        if missing:
            st.caption(f"{len(missing)} of your players have no projection (no minutes this season).")

        st.markdown("#### Replace")
        out_id = st.selectbox("Replace", list(mine.sort_values(["position", "xPts_total"]).index),
                              format_func=lambda i: label(mine.loc[i], short), label_visibility="collapsed",
                              index=None, placeholder="Pick one of your players", key="out")
        if out_id is not None:
            me = mine.loc[out_id]
            budget = sell[out_id] + bank
            clubs = mine.drop(out_id)["team"].value_counts()
            full = set(clubs[clubs >= 3].index)                 # FPL: at most 3 players per club
            pool = df[(df["position"] == me["position"]) & (df["price"] <= budget + 1e-9)
                      & ((~df.index.isin(ids) & ~df["team"].isin(full)) | (df.index == out_id))]
            pool = tiered(pool.drop(columns=["tier", "p_leader", "break_from", "break_p"]), h, params)
            better = pool[pool["xPts_total"] > me["xPts_total"]]
            edge = better[tiers.win_prob(better["xPts_total"] - me["xPts_total"], h, params) >= params["threshold"]]
            sells = (f"sells for £{sell[out_id]:.1f}m" if abs(sell[out_id] - me["price"]) < 0.05
                     else f"sells for £{sell[out_id]:.1f}m, not his £{me['price']:.1f}m price")
            blocked = f" · none from {', '.join(sorted(full))} (3 already)" if full else ""
            st.markdown(f'<div class="note">{html.escape(me["web_name"])} {sells} · {me["position"]} up to '
                        f'£{budget:.1f}m{html.escape(blocked)} · {len(edge)} have a real edge over him over {span}, '
                        f'{len(better) - len(edge)} more are within noise of him</div>', unsafe_allow_html=True)
            show = pool[(pool["xPts_total"].rank(ascending=False, method="first") <= 24) | (pool.index == out_id)]
            st.markdown(board.board(show, gws, short, tiers.label, mark=out_id,
                                    names=dict(zip(pool.index, pool["web_name"]))), unsafe_allow_html=True)
            if len(show) < len(pool):
                st.markdown(f'<div class="note">{len(pool) - len(show)} cheaper or weaker options not shown</div>',
                            unsafe_allow_html=True)
            cands = [i for i in pool.index if i != out_id]
            in_id = st.selectbox("Compare with", cands, format_func=lambda i: label(pool.loc[i], short),
                                 index=0 if cands else None, key="cmp")
            if in_id is not None:
                compare(pool.loc[in_id], me, gws, span, params)

if page == "Players":
    c1, c2 = st.columns([2, 3])
    pos = c1.segmented_control("Position", POSITIONS, default="MID", label_visibility="collapsed") or "MID"
    lens = c2.segmented_control("Minutes", ["Expected minutes", "If they start"], default="Expected minutes",
                                label_visibility="collapsed") or "Expected minutes"
    g = df[df["position"] == pos]
    if lens == "If they start":
        seen = g["s_starts"].fillna(0) >= MIN_STARTS
        hidden = int((~seen).sum())
        if not st.toggle(f"Show {hidden} players with fewer than {MIN_STARTS} starts", key="unproven"):
            g = g[seen]
        g = tiered(if_starts(g.drop(columns=["tier", "p_leader", "break_from", "break_p"]), gws), h, params)
        st.markdown(f'<div class="note">Points if each player plays 60+ minutes every game: who is best when he '
                    f'starts. Whether he starts is your call, from the news. Players who have started fewer than '
                    f'{MIN_STARTS} games this season are hidden: their numbers come mostly from their club and '
                    f'position, not from how they play.</div>', unsafe_allow_html=True)
    st.markdown(board.board(g, gws, short, tiers.label, max_rows=40), unsafe_allow_html=True)

if page == "Compare":
    everyone = list(df.sort_values("xPts_total", ascending=False).index)
    c1, c2 = st.columns(2)
    x = c1.selectbox("Player", everyone, format_func=lambda i: label(df.loc[i], short), index=None,
                     placeholder="Type a player's name", key="x")
    BENCH = -1
    y = c2.selectbox("Against", [BENCH] + everyone, index=0, key="y",
                     format_func=lambda i: "Typical player at his position and price" if i == BENCH
                     else label(df.loc[i], short))
    s1 = c1.checkbox("Assume he starts every game", key="xs")
    s2 = c2.checkbox("Assume he starts every game", key="ys", disabled=y == BENCH)
    if x is not None:
        me = if_starts(df.loc[x], gws) if s1 else df.loc[x]
        base = df.loc[x]
        ours, start, theirs = base.get(f"xPts_{t0}"), base.get(f"start_{t0}"), base.get("ep_next")
        if pd.notna(theirs) and pd.notna(ours):
            st.markdown(f'<div class="note">GW{t0}: we project {ours:.1f} ({start:.1f} if he starts), FPL\'s own '
                        f'forecast is {float(theirs):.1f}{" · " + html.escape(base["flag"]) if base["flag"] else ""}'
                        f'</div>', unsafe_allow_html=True)
        bench = benchmark(df, base, gws) if y == BENCH else None
        if bench is not None and s1:                 # starters against starters
            bench = if_starts(bench, gws)
            bench["about"] += ", all assumed to start"
        other = (bench if y == BENCH else
                 (if_starts(df.loc[y], gws) if s2 else df.loc[y]) if y != x else None)
        lines = [per90(df.loc[x])] + ([per90(df.loc[y])] if y not in (BENCH, x) else [])
        for on, i in ((s1, x), (s2 and y != BENCH, y)):
            n_st = df.loc[i, "s_starts"] if i in df.index else None
            if on and (pd.isna(n_st) or n_st < MIN_STARTS):
                lines.append(f'<span style="color:var(--warn)">{html.escape(df.loc[i, "web_name"])} has started '
                             f'{0 if pd.isna(n_st) else int(n_st)} games this season: "if he starts" is mostly a '
                             f'guess from his club and position.</span>')
        st.markdown(f'<div class="note">{"<br>".join(lines)}</div>', unsafe_allow_html=True)
        if other is None:
            st.caption("Pick a different player to compare with." if y == x else
                       "No regulars at his position and price to compare with.")
        else:
            if y == BENCH:
                st.markdown(f'<div class="note">{html.escape(other["about"])}</div>', unsafe_allow_html=True)
            compare(me, other, gws, span, params)

if page == "Fixtures":
    ATT, DEF = "For attackers: goals", "For defenders: clean sheets"
    view = st.segmented_control("View", [ATT, DEF], default=ATT, label_visibility="collapsed") or ATT
    col = "xg" if view == ATT else "cs"
    fx = table[table["gw"].isin(gws)].drop_duplicates(["team", "gw"]).copy()
    fx["ga"] = -np.log(fx["cs"].clip(1e-6, 1))                          # opponent's expected goals
    piv = {c: fx.pivot_table(index="team", columns="gw", values=c, aggfunc="first") for c in (col, "xg", "ga", "cs")}
    lab = fx.pivot_table(index="team", columns="gw", values="label", aggfunc="first")
    f = piv[col]
    usual = (table.drop_duplicates(["team", "gw"]).assign(ga=lambda d: -np.log(d["cs"].clip(1e-6, 1)))
             .groupby("team")[col].mean())                              # the club's usual over all 8 weeks
    f["total"] = f.fillna(0).sum(axis=1)
    f = f.sort_values("total", ascending=False)
    fmt = (lambda v: f"{v:.0%}") if col == "cs" else (lambda v: f"{v:.1f}")

    def shade(v: float, team: str) -> str:
        """Green when easier than this club's usual fixture, red when harder, grey near usual.
        Full colour at 1.5x (or 1/1.5x) the usual."""
        x = max(-1.0, min(1.0, float(np.log(v / usual[team]) / np.log(1.5))))
        rgb = "0,255,135" if x > 0 else "255,92,92"
        return f"rgba({rgb},{0.06 + 0.5 * abs(x):.2f})"

    rows = []
    for team, r in f.iterrows():
        cells = []
        for g_ in gws:
            v = r.get(g_)
            if pd.isna(v):
                cells.append('<td style="color:var(--ink-faint)">no game</td>')
                continue
            tip = (f"{team} {lab.at[team, g_]}: {team} expected to score {piv['xg'].at[team, g_]:.1f}, "
                   f"concede {piv['ga'].at[team, g_]:.1f} · clean sheet {piv['cs'].at[team, g_]:.0%}")
            cells.append(f'<td title="{html.escape(tip)}" style="background:{shade(float(v), team)}">'
                         f'<b>{html.escape(str(lab.at[team, g_]))}</b> '
                         f'<span style="color:var(--ink-dim)">{fmt(v)}</span></td>')
        rows.append(f"<tr><td>{html.escape(team)}</td>{''.join(cells)}<td class='t'>{r['total']:.1f}</td></tr>")
    head = "".join(f"<th>GW{g_}</th>" for g_ in gws)
    what = ("Number: the club's expected goals." if col == "xg" else "Number: the club's chance of a clean sheet.")
    total = "expected goals" if col == "xg" else "expected clean sheets"
    sw = 'display:inline-block;width:10px;height:10px;margin:0 4px -1px 10px;background:'
    legend = (f'Colour: the fixture against the club\'s usual.<span style="{sw}rgba(255,92,92,.55)"></span>harder'
              f'<span style="{sw}rgba(0,255,135,.55)"></span>easier')
    st.markdown(f'<div class="note" style="margin-bottom:6px">{legend} &nbsp;·&nbsp; {what} '
                f'Total: {total} over {span}, best first. Hover a fixture for both sides.</div>'
                f'<div style="overflow-x:auto"><table class="fx"><tr><th>Club</th>{head}<th>Total</th></tr>'
                f'{"".join(rows)}</table></div>', unsafe_allow_html=True)
