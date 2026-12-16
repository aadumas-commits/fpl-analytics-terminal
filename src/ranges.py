"""
ranges.py — whole-match simulation of FPL points, for each player's range of outcomes.

Every fixture is simulated jointly for both clubs:
- goals from the market's expected goals;
- each goal and assist handed to a player in proportion to his
  empirical-Bayes share of the team's xG / xA while on the pitch;
- clean sheets and goals conceded from the opponent's drawn goals;
- saves from the opponent's expected goals;
- bonus by ranking simulated BPS inside the match.

Teammates are therefore correlated, which is what makes the ranges honest:
simulating players independently (eval/structural.py, S_dist) failed the
2025-26 check, this passed it (eval/DEVLOG.md, improvement 5).

Held out by season (F2 = ranked probability score over 9 point classes;
lower is better), compared with mapping the point projection onto how
similar projections turned out:

    development  F2 0.1255 vs 0.1269   P(10+) Brier 0.0382 vs 0.0388
    2025-26      F2 0.1330 vs 0.1347   P(10+) Brier 0.0430 vs 0.0436

As a point forecast it is worse than the live blend, so the app keeps the
blend for the projection and uses this only for the ranges.

scripts/update.py fits the global parameters on the past seasons and each
player's state at the coming deadline, and feeds it the model's own chances
of playing (src/model.py), so the minutes behind the range and the
projection are the same.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.matches import CS_PTS, POSITIONS as POS, goal_points

HALF_LIFE = 120.0
RES_K = 5.0
# Point classes of the evaluation: <=0, 1, 2, 3, 4-5, 6-7, 8-9, 10-12, 13+.
CLASSES = [-99, 0.5, 1.5, 2.5, 3.5, 5.5, 7.5, 9.5, 12.5, 99]


def history(m: pd.DataFrame) -> pd.DataFrame:
    """The per-match table (src/matches.py) with the team totals the simulator fits on."""
    m = m.copy()
    tm = m.groupby(["team", "fixture"]).agg(team_xg=("expected_goals", "sum"), team_xa=("expected_assists", "sum"))
    m = m.merge(tm, on=["team", "fixture"], how="left")
    opp = tm.reset_index().rename(columns={"team": "opponent", "team_xg": "opp_xg"})
    m = m.merge(opp[["opponent", "fixture", "opp_xg"]], on=["opponent", "fixture"], how="left")
    m["cls"] = np.where(m["minutes"] == 0, 0, np.where(m["minutes"] < 60, 1, 2))
    m["cs"] = ((m["goals_conceded"] == 0) & (m["cls"] == 2)).astype(int)
    m["era_new"] = (m["season"] >= "2025-26").astype(int)
    m["price"] = m["value"] / 10
    return m


# ── Global parameters, fitted on training seasons ───────────────────────────

def bps_design(df):
    cols = {}
    for e in (0, 1):
        for p in POS:
            for c in (1, 2):
                cols[f"i_{e}_{p}_{c}"] = ((df["era_new"] == e) & (df["position"] == p) & (df["cls"] == c)).astype(float)
    for p in POS:
        cols[f"g_{p}"] = df["goals_scored"] * (df["position"] == p)
        cols[f"cs_{p}"] = df["cs"] * (df["position"] == p)
    cols["a"] = df["assists"]
    for p in ("GK", "DEF"):
        cols[f"gc_{p}"] = df["goals_conceded"] * (df["position"] == p) * (df["cls"] == 2)
    cols["sv"] = df["saves"].fillna(0) * (df["position"] == "GK")
    return pd.DataFrame(cols, index=df.index).astype(float)


def _split_half_alpha(df, x, e, m_of):
    """Gamma shape from the covariance of a player's rate in alternate matches.

    Method of moments with Poisson noise does not work for xG, which is far
    smoother than a count, so the true spread between players is the
    covariance between his odd-match and even-match rates."""
    d = df.sort_values("kickoff").copy()
    d["half"] = d.groupby(["season", "name"]).cumcount() % 2
    a = d.groupby(["season", "name", "half"]).agg(X=(x, "sum"), E=(e, "sum"), price=("price", "mean")).reset_index()
    a = a[a["E"] > 0.5]
    a["r"] = a["X"] / (a["E"] * m_of(a))
    w = a.pivot_table(index=["season", "name"], columns="half", values="r").dropna()
    if len(w) < 10:
        return 2.0
    vb = np.cov(w[0], w[1])[0, 1]
    return float(min(max(1 / max(vb, 1e-3), 0.5), 200.0))


def share_prior(h, x, expo):
    """Per position: prior mean exp(a + b log price) and gamma shape α (split-half)."""
    out = {}
    hp = h[h["minutes"] > 0].assign(_e=lambda d: d[expo] * d["minutes"] / 90)
    agg = hp.groupby(["season", "name", "position"]).agg(X=(x, "sum"), E=("_e", "sum"), price=("price", "mean")).reset_index()
    for p in POS:
        a = agg[(agg["position"] == p) & (agg["E"] > 1.0)]
        X = sm.add_constant(np.log(a["price"].clip(lower=3.5)))
        glm = sm.GLM(a["X"], X, family=sm.families.Poisson(), offset=np.log(a["E"])).fit()
        c0, c1 = float(glm.params.iloc[0]), float(glm.params.iloc[1])
        alpha = _split_half_alpha(hp[hp["position"] == p], x, "_e",
                                  lambda q: np.exp(c0 + c1 * np.log(q["price"].clip(lower=3.5))))
        out[p] = (c0, c1, alpha)
    return out


def fit_globals(hs):
    h = pd.concat(hs, ignore_index=True)
    g = {"prior_xg": share_prior(h, "expected_goals", "team_xg"),
         "prior_xa": share_prior(h, "expected_assists", "team_xa")}
    goals = h.groupby(["team", "fixture"])["goals_scored"].sum().sum()
    g["q_assist"] = float(h["assists"].sum() / max(goals, 1))
    g["min_cls"] = {1: float(h.loc[h["cls"] == 1, "minutes"].mean()), 2: float(h.loc[h["cls"] == 2, "minutes"].mean())}
    gk = h[(h["position"] == "GK") & (h["cls"] == 2)]
    g["kappa0"] = float(gk["saves"].sum() / gk["opp_xg"].sum())
    k0 = g["kappa0"]
    g["kappa_alpha"] = _split_half_alpha(gk, "saves", "opp_xg", lambda q: k0)
    new = h[(h["era_new"] == 1) & (h["cls"] == 2)]
    g["dc"] = {}
    for p in POS:
        x = new[new["position"] == p].groupby(["season", "name"])["defcon_pts"].agg(
            k=lambda s: (s > 0).sum(), n="size")
        x = x[x["n"] >= 5]
        if len(x) < 5 or x["k"].sum() == 0:
            g["dc"][p] = (0.0, 1.0)
            continue
        pr = x["k"] / x["n"]
        mu, var = pr.mean(), pr.var() - np.mean(pr.mean() * (1 - pr.mean()) / x["n"])
        strength = max(mu * (1 - mu) / max(var, 1e-4) - 1, 2.0)
        g["dc"][p] = (float(mu * strength), float((1 - mu) * strength))
    played = h[h["cls"] > 0]
    Xb = bps_design(played)
    beta, *_ = np.linalg.lstsq(Xb.to_numpy(), played["bps"].to_numpy(), rcond=None)
    g["bps_cols"], g["bps_beta"] = list(Xb.columns), beta
    res = played["bps"].to_numpy() - Xb.to_numpy() @ beta
    g["bps_sd"] = pd.Series(res, index=played.index).groupby(played["position"]).std().to_dict()
    g["other"] = played.groupby("position")["rest"].mean().to_dict()
    return g


# ── Player state at a deadline ───────────────────────────────────────────────

def player_state(hist, deadline, g):
    past = hist[hist["kickoff"] < deadline]
    w = 0.5 ** ((deadline - past["kickoff"]).dt.total_seconds().to_numpy() / 86400 / HALF_LIFE)
    p = past.assign(w=w, pl=past["minutes"] / 90)
    on = p["minutes"] > 0
    st = pd.DataFrame({
        "Xg": (p["w"] * p["expected_goals"]).groupby(p["name"]).sum(),
        "Eg": (p["w"] * p["team_xg"] * p["pl"]).groupby(p["name"]).sum(),
        "Xa": (p["w"] * p["expected_assists"]).groupby(p["name"]).sum(),
        "Ea": (p["w"] * p["team_xa"] * p["pl"]).groupby(p["name"]).sum()})
    gk = p[(p["position"] == "GK") & (p["cls"] == 2)]
    st["Sv"] = (gk["w"] * gk["saves"]).groupby(gk["name"]).sum()
    st["Ev"] = (gk["w"] * gk["opp_xg"]).groupby(gk["name"]).sum()
    new = p[(p["era_new"] == 1) & (p["cls"] == 2)]
    st["dk"] = (new["w"] * (new["defcon_pts"] > 0)).groupby(new["name"]).sum()
    st["dn"] = new["w"].groupby(new["name"]).sum()
    pl = p[on]
    Xb = bps_design(pl).reindex(columns=g["bps_cols"], fill_value=0.0)
    res = pl["bps"].to_numpy() - Xb.to_numpy() @ g["bps_beta"]
    st["R"] = pd.Series(pl["w"].to_numpy() * res, index=pl.index).groupby(pl["name"]).sum()
    st["Rn"] = pl["w"].groupby(pl["name"]).sum()
    return st.fillna(0.0)


def rates(rows, st, g):
    s = st.reindex(rows["player"]).fillna(0.0).set_index(rows.index)
    pos, price = rows["position"], rows["price"].fillna(rows["position"].map({"GK": 4.5, "DEF": 4.5, "MID": 5.5, "FWD": 6.0}))
    out = pd.DataFrame(index=rows.index)
    for k, X, E in (("xg", "Xg", "Eg"), ("xa", "Xa", "Ea")):
        a = pos.map(lambda p: g[f"prior_{k}"][p][0]); b = pos.map(lambda p: g[f"prior_{k}"][p][1])
        al = pos.map(lambda p: g[f"prior_{k}"][p][2])
        m = np.exp(a + b * np.log(price.clip(lower=3.5)))
        out[f"sh_{k}"] = (al + s[X]) / (al / m + s[E])
    ka = g["kappa_alpha"]
    out["kappa"] = (ka + s["Sv"]) / (ka / g["kappa0"] + s["Ev"])
    da = pos.map(lambda p: g["dc"][p][0]); db = pos.map(lambda p: g["dc"][p][1])
    out["dc"] = (da + s["dk"]) / (da + db + s["dn"])
    out["res"] = s["R"] / (s["Rn"] + RES_K)
    return out


# ── Simulation ───────────────────────────────────────────────────────────────

def simulate_fixture(fr, season, g, rng, D=1000):
    """fr: both clubs' rows for one fixture. Returns points draws (n x D)."""
    n = len(fr)
    pos = fr["position"].to_numpy()
    u = rng.random((n, D))
    p0, p1 = fr["p0"].to_numpy()[:, None], fr["p1"].to_numpy()[:, None]
    cls = np.where(u < p0, 0, np.where(u < p0 + p1, 1, 2))
    mins = np.where(cls == 2, g["min_cls"][2], np.where(cls == 1, g["min_cls"][1], 0.0)) / 90
    goals = np.zeros((n, D)); assists = np.zeros((n, D)); team_goals = {}
    for team in fr["team"].unique():
        ix = np.flatnonzero(fr["team"].to_numpy() == team)
        lam = float(fr["lam_for"].iloc[ix[0]])
        N = rng.poisson(lam, D)
        wg = fr["sh_xg"].to_numpy()[ix, None] * mins[ix]
        wa = fr["sh_xa"].to_numpy()[ix, None] * mins[ix]
        for wmat, total, out in ((wg, N, goals), (wa, rng.binomial(N, min(g["q_assist"], 1.0)), assists)):
            tot = wmat.sum(0)
            scale = np.where(tot > 1, 1 / tot, 1.0)            # shares cannot exceed the team
            pv = np.vstack([wmat * scale, np.clip(1 - tot * scale, 0, 1)]).T
            pv = pv / pv.sum(1, keepdims=True)
            draws = rng.multinomial(total, pv)
            out[ix] = draws[:, :-1].T
        team_goals[team] = N
    teams = list(team_goals)
    ga = np.zeros((n, D))
    for team in teams:
        other = [t for t in teams if t != team]
        if other:
            ga[fr["team"].to_numpy() == team] = team_goals[other[0]]
        else:                                                  # opponent not in the rows: its λ
            lam_ag = float(fr.loc[fr["team"] == team, "lam_against"].iloc[0])
            ga[fr["team"].to_numpy() == team] = rng.poisson(lam_ag, D)
    full, played = cls == 2, cls > 0
    gkdef = np.isin(pos, ["GK", "DEF"])[:, None]
    cs = full & (ga == 0)
    saves = np.where((pos == "GK")[:, None] & played,
                     rng.poisson(fr["kappa"].to_numpy()[:, None] * fr["lam_against"].to_numpy()[:, None] * mins), 0)
    dc = (rng.random((n, D)) < fr["dc"].to_numpy()[:, None]) & full if season >= "2025-26" else np.zeros((n, D), bool)
    # BPS and bonus inside the match.
    beta = dict(zip(g["bps_cols"], g["bps_beta"]))
    era = int(season >= "2025-26")
    bps = np.zeros((n, D))
    for i, p in enumerate(pos):
        bps[i] = (np.where(cls[i] == 1, beta.get(f"i_{era}_{p}_1", 0), np.where(cls[i] == 2, beta.get(f"i_{era}_{p}_2", 0), 0))
                  + beta[f"g_{p}"] * goals[i] + beta[f"cs_{p}"] * cs[i] + beta["a"] * assists[i]
                  + (beta.get(f"gc_{p}", 0) * ga[i] * full[i]) + (beta["sv"] * saves[i] if p == "GK" else 0))
    bps += fr["res"].to_numpy()[:, None] + rng.normal(0, 1, (n, D)) * np.array([g["bps_sd"].get(p, 5) for p in pos])[:, None]
    bps = np.where(played, bps, -1e9)
    bonus = np.zeros((n, D))
    if n >= 3:
        top = np.argsort(-bps, axis=0)[:3]
        for rank, pts in enumerate((3, 2, 1)):
            idx = top[rank]
            ok = played[idx, np.arange(D)]
            bonus[idx[ok], np.arange(D)[ok]] = pts
    gp = np.array([goal_points(season)[p] for p in pos])[:, None]
    csv = np.array([CS_PTS[p] for p in pos])[:, None]
    other = np.array([g["other"].get(p, 0.0) for p in pos])[:, None]
    pts = (np.where(full, 2, np.where(played, 1, 0)) + gp * goals + 3 * assists + csv * cs
           - np.where(gkdef & full, ga // 2, 0) + saves // 3 + 2 * dc + bonus + other * played)
    return pts


def summarise(draws: np.ndarray) -> dict:
    """Per row of a (players x D) matrix of weekly points: the chances the
    app shows and the 80% range."""
    return {"p_blank": (draws <= 2).mean(1),
            "p_return": (draws >= 6).mean(1),
            "p_haul": (draws >= 10).mean(1),
            "q10": np.percentile(draws, 10, axis=1),
            "q90": np.percentile(draws, 90, axis=1)}


def simulate_weeks(rows: pd.DataFrame, season: str, g: dict, rng, t0: int, D: int = 1000):
    """rows: one per player and fixture, with player, team, opponent, gw,
    position, p0, p1, lam_for/against, and the rates() columns.

    Returns (weekly, draws): one row per player and gameweek (doubles summed
    draw by draw) with the chances the app shows and the 80% range, and the
    draws themselves, {"players", "gws", "pts": players x gameweeks x D},
    zero in a blank week, so the range of a total over any set of gameweeks
    is a sum over that set. Weeks are simulated independently of each other."""
    week = {}
    key = pd.Series([f"{gw}|" + "|".join(sorted((str(t), str(o))))
                     for gw, t, o in zip(rows["gw"], rows["team"], rows["opponent"])], index=rows.index)
    for _, fr in rows.groupby(key, sort=True):
        pts = simulate_fixture(fr.reset_index(drop=True), season, g, rng, D)
        for k, d in zip(zip(fr["gw"], fr["player"], fr["team"]), pts):
            week[k] = week[k] + d if k in week else d
    keys = list(week)
    weekly = pd.DataFrame(keys, columns=["gw", "player", "team"])
    for c, v in summarise(np.vstack([week[k] for k in keys])).items():
        weekly[c] = v
    players = sorted({pl for _, pl, _ in keys})
    gws = list(range(t0, int(rows["gw"].max()) + 1))
    pi, wi = {p: i for i, p in enumerate(players)}, {g_: i for i, g_ in enumerate(gws)}
    pts = np.zeros((len(players), len(gws), D), dtype=np.float32)
    for (gw, pl, _), d in week.items():
        pts[pi[pl], wi[gw]] += d
    return weekly, {"players": np.array(players), "gws": np.array(gws), "pts": pts}


def total_range(draws: dict, gws: list[int]) -> pd.DataFrame:
    """80% range of each player's total over any set of gameweeks."""
    cols = [i for i, g_ in enumerate(draws["gws"]) if g_ in set(gws)]
    tot = draws["pts"][:, cols, :].sum(axis=1)
    lo, hi = np.percentile(tot, [10, 90], axis=1)
    return pd.DataFrame({"q10_total": lo, "q90_total": hi}, index=draws["players"])
