"""Market-implied team strength for every coming fixture.

Pre-match betting odds (football-data.co.uk market averages) are turned into
expected goals for each side, and from the matches already played every club
gets an attack and a defence rating:

    log λ_home = μ + h + attack_home − defence_away
    log λ_away = μ +     attack_away − defence_home

A fixture in the coming round uses its own odds when they are published
(`fixtures.csv`); anything further ahead uses the ratings. This is exactly
how the score-parts model was evaluated (eval/DEVLOG.md, improvement 4, and
eval/ratings.py). Higher defence means fewer goals conceded.

scripts/update.py calls `refresh()` and `Market`.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

ODDS_DIR = Path(__file__).resolve().parents[1] / "data" / "odds"
BASE = "https://www.football-data.co.uk"
HALF_LIFE_DAYS = 90.0
PRIOR_MATCHES = 5
COLS = ["market lam for", "market lam against", "market p cs"]
# football-data names → FPL names
NAMES = {"Man United": "Man Utd", "Tottenham": "Spurs", "Coventry": "Coventry City",
         "Hull": "Hull City", "Ipswich": "Ipswich Town", "Nott'm Forest": "Nott'm Forest"}


def season_code(season: str) -> str:
    return season[2:4] + season[5:7]


def previous(season: str) -> str:
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[2:]}"


def refresh(season: str) -> list[str]:
    """Download this and last season's results-with-odds and the coming round.

    curl rather than urllib: the macOS resolver has been seen to fail on this
    host while `dig` works, and curl can then be pointed at the address.
    """
    ODDS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(f"{BASE}/mmz4281/{season_code(season)}/E0.csv", ODDS_DIR / f"E0_{season_code(season)}.csv"),
            (f"{BASE}/mmz4281/{season_code(previous(season))}/E0.csv",
             ODDS_DIR / f"E0_{season_code(previous(season))}.csv"),
            (f"{BASE}/fixtures.csv", ODDS_DIR / "fixtures.csv")]
    done = []
    for url, path in jobs:
        if path.exists() and "fixtures" not in path.name and season_code(season) not in path.name:
            done.append(path.name)                  # last season's file does not change
            continue
        tmp = path.with_suffix(".tmp")
        for extra in ([], _resolve_args()):
            r = subprocess.run(["curl", "-sSL", "-m", "60", *extra, "-o", str(tmp), url], capture_output=True)
            if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1000:
                tmp.replace(path)
                done.append(path.name)
                break
    return done


def _resolve_args():
    r = subprocess.run(["dig", "+short", "www.football-data.co.uk", "@1.1.1.1"], capture_output=True, text=True)
    ip = next((x for x in r.stdout.split() if x[:1].isdigit()), None)
    return ["--resolve", f"www.football-data.co.uk:443:{ip}"] if ip else []


def _rates(ph, pd_, pa, pover):
    k = np.arange(11)

    def loss(x):
        lh, la = np.exp(x)
        m = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
        h, d = np.tril(m, -1).sum(), np.trace(m)
        err = [h - ph, d - pd_, (1 - h - d) - pa]
        if not math.isnan(pover):
            err.append(m[np.add.outer(k, k) >= 3].sum() - pover)
        return float(np.sum(np.square(err)))

    r = minimize(loss, x0=np.log([1.4, 1.1]), method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-10})
    return np.exp(r.x)


def _matches(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "home", "away", "lam_h", "lam_a"])
    o = pd.read_csv(path, encoding="utf-8-sig")
    if "Div" in o.columns:
        o = o[o["Div"] == "E0"]
    rows = []
    for _, r in o.iterrows():
        h, d, a = r.get("AvgH"), r.get("AvgD"), r.get("AvgA")
        if not all(pd.notna([h, d, a])):
            continue
        inv = np.array([1 / h, 1 / d, 1 / a])
        ph, pdr, pa = inv / inv.sum()
        ov, un = r.get("Avg>2.5"), r.get("Avg<2.5")
        pover = (1 / ov) / (1 / ov + 1 / un) if pd.notna(ov) and pd.notna(un) else float("nan")
        lh, la = _rates(ph, pdr, pa, pover)
        rows.append({"date": pd.to_datetime(r["Date"], dayfirst=True),
                     "home": NAMES.get(r["HomeTeam"], r["HomeTeam"]),
                     "away": NAMES.get(r["AwayTeam"], r["AwayTeam"]), "lam_h": lh, "lam_a": la})
    # Columns even when empty: midweek, football-data's fixtures.csv can list no Premier League games at all.
    return pd.DataFrame(rows, columns=["date", "home", "away", "lam_h", "lam_a"])


def _solve(m, w, teams, prior=None, prior_w=0.0, prior_teams=()):
    n = len(teams)
    ix = {t: i for i, t in enumerate(teams)}
    rows, y, ww = [], [], []
    for (hm, aw, lh, la), wt in zip(m[["home", "away", "lam_h", "lam_a"]].itertuples(index=False), w):
        r = np.zeros(2 + 2 * n); r[0] = 1; r[1] = 1; r[2 + ix[hm]] = 1; r[2 + n + ix[aw]] = -1
        rows.append(r); y.append(np.log(lh)); ww.append(wt)
        r = np.zeros(2 + 2 * n); r[0] = 1; r[2 + ix[aw]] = 1; r[2 + n + ix[hm]] = -1
        rows.append(r); y.append(np.log(la)); ww.append(wt)
    for t in prior_teams:
        r = np.zeros(2 + 2 * n); r[2 + ix[t]] = 1; rows.append(r); y.append(prior[0]); ww.append(prior_w)
        r = np.zeros(2 + 2 * n); r[2 + n + ix[t]] = 1; rows.append(r); y.append(prior[1]); ww.append(prior_w)
    for blk in (slice(2, 2 + n), slice(2 + n, 2 + 2 * n)):
        r = np.zeros(2 + 2 * n); r[blk] = 1; rows.append(r); y.append(0.0); ww.append(1e3)
    X, y, sw = np.array(rows), np.array(y), np.sqrt(np.array(ww))
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return {"mu": beta[0], "home": beta[1],
            "attack": dict(zip(teams, beta[2:2 + n])), "defence": dict(zip(teams, beta[2 + n:]))}


class Market:
    """Ratings at a date plus the coming round's own odds."""

    def __init__(self, season: str, clubs, when=None):
        prev = _matches(ODDS_DIR / f"E0_{season_code(previous(season))}.csv")
        cur = _matches(ODDS_DIR / f"E0_{season_code(season)}.csv")
        if cur.empty and prev.empty:
            raise FileNotFoundError(f"no odds in {ODDS_DIR}")
        when = pd.Timestamp(when or pd.Timestamp.now())
        when = (when.tz_convert(None) if when.tzinfo else when).normalize()   # odds dates are plain days
        m = pd.concat([prev, cur], ignore_index=True)
        m = m[m["date"] < when]
        # Promoted-side prior: the previous season's three weakest clubs.
        pt = sorted(set(prev["home"]) | set(prev["away"]))
        r0 = _solve(prev, np.ones(len(prev)), pt)
        worst = sorted(pt, key=lambda t: r0["attack"][t] + r0["defence"][t])[:3]
        prior = (float(np.mean([r0["attack"][t] for t in worst])), float(np.mean([r0["defence"][t] for t in worst])))
        clubs = list(clubs)
        teams = sorted(set(m["home"]) | set(m["away"]) | set(clubs))
        counts = pd.concat([m["home"], m["away"]]).value_counts()
        thin = [t for t in clubs if counts.get(t, 0) < PRIOR_MATCHES]
        w = 0.5 ** ((when - m["date"]).dt.days.to_numpy() / HALF_LIFE_DAYS)
        self.r = _solve(m, w, teams, prior, PRIOR_MATCHES, thin)
        up = _matches(ODDS_DIR / "fixtures.csv")
        self.own = {}
        for hm, aw, lh, la in up[["home", "away", "lam_h", "lam_a"]].itertuples(index=False):
            self.own[(hm, aw, True)] = (lh, la)
            self.own[(aw, hm, False)] = (la, lh)
        self.ratings_date = when

    def lam(self, team, opp, home, lead):
        if lead == 0 and (team, opp, bool(home)) in self.own:
            return self.own[(team, opp, bool(home))]
        r = self.r
        a, d = r["attack"], r["defence"]
        lf = r["mu"] + (r["home"] if home else 0.0) + a.get(team, 0.0) - d.get(opp, 0.0)
        la = r["mu"] + (0.0 if home else r["home"]) + a.get(opp, 0.0) - d.get(team, 0.0)
        return float(np.exp(lf)), float(np.exp(la))

    def attach(self, rows: pd.DataFrame, lead: int) -> pd.DataFrame:
        rows = rows.copy()
        home = rows["home"].astype(str).str.lower().isin(["true", "1", "1.0"])
        v = [self.lam(t, o, h, lead) for t, o, h in zip(rows["team"], rows["opponent"], home)]
        rows["market lam for"] = [x[0] for x in v]
        rows["market lam against"] = [x[1] for x in v]
        rows["market p cs"] = np.exp(-rows["market lam against"])
        rows["lead"] = lead
        return rows
