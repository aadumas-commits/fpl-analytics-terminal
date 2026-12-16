"""
board.py — HTML for the tier boards and the X-or-Y card.

Pure functions returning HTML strings for st.markdown(unsafe_allow_html=True),
styled with the app's tokens (app.py :root). One series, so no legend:
a dot at the projected total and a hairline for the 80% simulated range, on
one shared scale per position. Colour carries no rank; tiers are separated by
space and a labelled divider that names the gap that opened them.
"""
from __future__ import annotations

import html
import math

import pandas as pd

CSS = """
<style>
.tb { font-family: var(--mono); font-variant-numeric: tabular-nums; color: var(--ink); }
.tb-head, .tb-row { display: grid; align-items: center; column-gap: 12px;
  grid-template-columns: minmax(120px, 1.1fr) 44px 52px 58px minmax(200px, 2.4fr) 58px 48px 52px; }
.tb-head { font-size: 0.62rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--green-dim);
  padding: 0 10px 6px 10px; border-bottom: 1px solid var(--line); }
.tb-head .r, .tb-row .r { text-align: right; }
.tb-tier { margin-top: 14px; border: 1px solid var(--line); background: var(--surface); }
.tb-tier:first-of-type { margin-top: 10px; }
.tb-cap { display: flex; align-items: baseline; gap: 10px; padding: 7px 10px 6px 10px;
  border-bottom: 1px solid var(--line-dim); font-size: 0.68rem; color: var(--ink-dim); }
.tb-chip { background: var(--green); color: var(--bg); font-weight: 700; letter-spacing: 0.16em;
  font-size: 0.64rem; padding: 2px 7px; }
.tb-cap b { color: var(--ink); font-weight: 600; }
.tb-row { padding: 4px 10px; font-size: 0.78rem; border-top: 1px solid var(--line-dim); }
.tb-row:first-of-type { border-top: none; }
.tb-row:hover { background: var(--surface-2); }
.tb-name { color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tb-dim { color: var(--ink-dim); }
.tb-tot { color: var(--ink); font-weight: 700; }
.tb-rng { position: relative; height: 16px; margin: 0 6px; }
.tb-rng .ln { position: absolute; top: 7px; height: 2px; border-radius: 1px; background: var(--ink-faint); }
.tb-rng .dt { position: absolute; top: 3px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50%;
  background: var(--green); box-shadow: 0 0 0 2px var(--surface); }
.tb-row:hover .tb-rng .dt { box-shadow: 0 0 0 2px var(--surface-2); }
.tb-ax { position: relative; height: 12px; margin: 0 6px; }
.tb-ax span { position: absolute; transform: translateX(-50%); color: var(--ink-faint); letter-spacing: 0; }
.tb-me { background: var(--surface-2); box-shadow: inset 3px 0 0 var(--green); }
.tb-flag { color: var(--warn); font-size: 0.62rem; margin-left: 6px; letter-spacing: 0.04em; }
@media (max-width: 700px) {
  .tb-head, .tb-row { grid-template-columns: minmax(90px, 1fr) 34px 38px 40px 48px; column-gap: 8px; }
  .tb-head > :nth-child(5), .tb-row > :nth-child(5), .tb-head > :nth-child(7), .tb-row > :nth-child(7),
  .tb-head > :nth-child(8), .tb-row > :nth-child(8) { display: none; }
  .mu-cols { grid-template-columns: 1fr; }
  .mu { overflow-x: auto; }
}
.tb-more { padding: 5px 10px; font-size: 0.68rem; color: var(--ink-faint); border-top: 1px solid var(--line-dim); }
.xy { border: 1px solid var(--line); background: var(--surface); padding: 12px 14px; font-family: var(--mono); color: var(--ink); }
.xy-top { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--ink); }
.xy-top .tb-dim { font-size: 0.7rem; }
.xy-bar { display: flex; gap: 2px; height: 10px; margin: 8px 0 6px 0; }
.xy-bar div { height: 100%; }
.xy-res { font-size: 0.8rem; color: var(--ink-dim); }
.xy-res b { color: var(--ink); font-size: 1.05rem; }
</style>
"""

def _scale(hi: float):
    top = max(10.0, math.ceil(hi / 10.0) * 10.0)
    return top, (lambda v: 100.0 * max(0.0, min(float(v), top)) / top)


def _axis(top: float, x) -> str:
    step = 10 if top <= 60 else 20
    ticks = "".join(f'<span style="left:{x(t):.2f}%">{int(t)}</span>' for t in range(0, int(top) + 1, step))
    return f'<div class="tb-ax">{ticks}</div>'


def _range(lo, mid, hi, x) -> str:
    line = ("" if pd.isna(lo) or pd.isna(hi) else
            f'<div class="ln" style="left:{x(lo):.2f}%;width:{max(x(hi) - x(lo), 0.5):.2f}%"></div>')
    return f'<div class="tb-rng">{line}<div class="dt" style="left:{x(mid):.2f}%"></div></div>'


def _pct(v) -> str:
    return "" if pd.isna(v) else f"{v:.0%}"


def board(df: pd.DataFrame, gws: list[int], short: dict, label, max_rows: int | None = None,
          mark=None, flat: str | None = None, top: float | None = None, header: bool = True,
          names: dict | None = None) -> str:
    """df: one position, sorted by xPts_total, with web_name, player, team,
    price, tier, break_from, break_p, xPts_<gw>, xPts_total, q10_total,
    q90_total, p_haul_<g0>, p_blank_<g0>, flag. `label` formats a win chance;
    `mark` highlights one player. `flat` draws one block titled with it and
    shows each player's tier as a number (the squad view); `top` fixes the
    scale so several boards line up."""
    g0 = gws[0]
    span = span_of(gws)
    hi = df[["xPts_total", "q90_total"]].max().max() if "q90_total" in df else df["xPts_total"].max()
    top, x = _scale(top if top is not None else float(hi) if pd.notna(hi) else 10.0)
    head = (f'<div class="tb-head"><div>Player</div><div>Club</div><div class="r">£m</div>'
            f'<div class="r">GW{g0}</div><div>{_axis(top, x)}</div><div class="r" title="{span}">{span if "," not in span else f"{len(gws)} GWs"}</div>'
            f'<div class="r">10+</div><div class="r">Blank</div></div>')
    out = [CSS, '<div class="tb">', head if header else ""]
    rows_out = 0
    groups = [(0, df)] if flat else df.groupby("tier", sort=True)
    for tier, g in groups:
        first = g.iloc[0]
        n = len(g)
        if flat:
            cap = html.escape(flat)
        elif tier == 1:
            cap = f"top of the position · {n} player{'s' if n > 1 else ''}"
        else:
            prev = (names or dict(zip(df["player"], df["web_name"]))).get(first["break_from"], "")
            cap = (f"<b>{html.escape(str(prev))}</b> outscores <b>{html.escape(str(first['web_name']))}</b> "
                   f"{label(first['break_p'])} of the time over {span} · {n} player{'s' if n > 1 else ''}")
        chip = "" if flat else f'<span class="tb-chip">TIER {int(tier)}</span>'
        out.append(f'<div class="tb-tier"><div class="tb-cap">{chip}{cap}</div>')
        shown = g if max_rows is None else g.head(max(max_rows - rows_out, 0))
        rows_out += len(shown)
        for _, r in shown.iterrows():
            weeks = " · ".join(f"GW{w} {r.get(f'xPts_{w}', float('nan')):.1f}" for w in gws
                               if pd.notna(r.get(f"xPts_{w}")))
            rng = ("" if pd.isna(r.get("q10_total")) else
                   f" · 80% range {r['q10_total']:.0f}–{r['q90_total']:.0f}")
            news = f" · {r['news']}" if r.get("news") else ""
            tip = html.escape(f"{r['name']} · {weeks}{rng}{news}")
            flag = f'<span class="tb-flag">{html.escape(r["flag"])}</span>' if r.get("flag") else ""
            me = " tb-me" if mark is not None and r["player"] == mark else ""
            if flat:
                flag = f'<span class="tb-dim" style="margin-left:6px">tier {int(r["tier"])}</span>' + flag
            out.append(
                f'<div class="tb-row{me}" title="{tip}">'
                f'<div class="tb-name">{html.escape(str(r["web_name"]))}{flag}</div>'
                f'<div class="tb-dim">{html.escape(short.get(r["team"], str(r["team"])[:3].upper()))}</div>'
                f'<div class="r tb-dim">{r["price"]:.1f}</div>'
                f'<div class="r">{r.get(f"xPts_{g0}", float("nan")):.1f}</div>'
                f'<div>{_range(r.get("q10_total"), r["xPts_total"], r.get("q90_total"), x)}</div>'
                f'<div class="r tb-tot">{r["xPts_total"]:.1f}</div>'
                f'<div class="r tb-dim">{_pct(r.get(f"p_haul_{g0}"))}</div>'
                f'<div class="r tb-dim">{_pct(r.get(f"p_blank_{g0}"))}</div></div>')
        if len(shown) < len(g):
            out.append(f'<div class="tb-more">and {len(g) - len(shown)} more in this tier</div>')
        out.append("</div>")
        if max_rows is not None and rows_out >= max_rows:
            break
    out.append("</div>")
    return "".join(out)


def xy_card(hi_name: str, hi_val: float, lo_name: str, lo_val: float, p: float, span: str,
            verdict: str, label) -> str:
    """The X-or-Y result: who is ahead, by how much, and how often that holds."""
    w = max(0.0, min(p, 1.0)) * 100
    return (CSS + f'<div class="xy"><div class="xy-top"><span>{html.escape(hi_name)} '
            f'<span class="tb-dim">{hi_val:.1f} pts</span></span><span><span class="tb-dim">{lo_val:.1f} pts</span> '
            f'{html.escape(lo_name)}</span></div>'
            f'<div class="xy-bar"><div style="width:{w:.1f}%;background:var(--green)"></div>'
            f'<div style="flex:1;background:var(--line)"></div></div>'
            f'<div class="xy-res"><b>{label(p)}</b> · {html.escape(hi_name)} outscores {html.escape(lo_name)} over '
            f'{span}: {verdict}. Projected {hi_val - lo_val:.1f} points apart.</div></div>')


# ── X-or-Y match-up ──────────────────────────────────────────────────────────

MU_CSS = """
<style>
.mu { font-family: var(--mono); font-variant-numeric: tabular-nums; color: var(--ink); border: 1px solid var(--line);
  border-top: none; background: var(--surface); padding: 4px 14px 12px 14px; }
.mu h4 { font-size: 0.62rem !important; letter-spacing: 0.14em; text-transform: uppercase; color: var(--green-dim) !important;
  margin: 12px 0 6px 0 !important; padding: 0 !important; background: none !important; font-weight: 600 !important; }
.mu-wk { display: grid; column-gap: 8px; row-gap: 0; font-size: 0.74rem; align-items: center; }
.mu-wk .h { font-size: 0.62rem; color: var(--ink-faint); letter-spacing: 0.08em; padding-bottom: 3px;
  border-bottom: 1px solid var(--line-dim); }
.mu-wk .r { text-align: right; }
.mu-wk .nm { color: var(--ink); font-weight: 600; padding-top: 6px; }
.mu-wk .lb { color: var(--ink-faint); font-size: 0.66rem; }
.mu-wk .fx { color: var(--ink-dim); font-size: 0.68rem; padding-top: 6px; }
.mu-wk .v { color: var(--ink-dim); }
.mu-wk .lead span { color: var(--ink); font-weight: 700; box-shadow: inset 0 -2px 0 var(--green); padding-bottom: 1px; }
.mu-sum { font-size: 0.72rem; color: var(--ink-dim); margin-top: 6px; }
.mu-sum b { color: var(--ink); }
.mu-tbl { display: grid; grid-template-columns: minmax(110px, 1fr) 90px 90px 150px; column-gap: 10px; white-space: nowrap;
  font-size: 0.74rem; }
.mu-tbl div { padding: 2px 0; border-top: 1px solid var(--line-dim); }
.mu-tbl .h { font-size: 0.62rem; color: var(--ink-faint); border-top: none; }
.mu-tbl .r { text-align: right; color: var(--ink-dim); }
.mu-tbl .k { color: var(--ink-dim); }
.mu-tbl .d { color: var(--ink); }
.mu-tbl .k { color: var(--ink-dim); }
.mu-cols { display: grid; grid-template-columns: 1fr 1fr; column-gap: 24px; }
.mu-tag { display: inline-block; border: 1px solid var(--line); color: var(--ink-dim); font-size: 0.62rem;
  padding: 1px 5px; margin: 0 4px 3px 0; }
</style>
"""

# Per game, in football units (app.py wide() computes them). Lower is better for "Team concedes".
PER_GAME = [("minutes", "Minutes", "{:.0f}", 1), ("goals", "Goals", "{:.2f}", 0.02),
            ("assists", "Assists", "{:.2f}", 0.02), ("clean_sheet", "Clean sheet", "{:.0%}", 0.02),
            ("team_concedes", "Team concedes", "{:.2f}", 0.05), ("saves", "Save points", "{:.2f}", 0.05),
            ("bonus", "Bonus points", "{:.2f}", 0.05), ("defcon", "DefCon hit", "{:.0%}", 0.02),
            ("points", "Expected points", "{:.2f}", 0.05)]
SETPIECE_TAGS = [("pen1", "Penalties, 1st"), ("pen2", "Penalties, 2nd"),
                 ("fk1", "Direct free kicks"), ("corner1", "Corners")]


def span_of(gws: list[int]) -> str:
    """GW16–18, 20: the chosen gameweeks, runs collapsed."""
    runs, start = [], gws[0]
    for a, b in zip(gws, gws[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start}" if start == a else f"{start}–{a}")
            start = b
    return "GW" + ", ".join(runs)


def _num(v, fmt):
    return "–" if v is None or pd.isna(v) else fmt.format(v)


def _team_metric(r, gw):
    """Clean-sheet chance for keepers and defenders, team expected goals otherwise."""
    if r["position"] in ("GK", "DEF"):
        return "CS", _num(r.get(f"cs_{gw}"), "{:.0%}")
    return "Team xG", _num(r.get(f"xg_{gw}"), "{:.2f}")


def _who_leads(x, y, gws):
    runs, cur = [], None
    for gw in gws:
        vx, vy = x.get(f"xPts_{gw}"), y.get(f"xPts_{gw}")
        if pd.isna(vx) and pd.isna(vy):
            continue
        lead = x["web_name"] if (0 if pd.isna(vx) else vx) >= (0 if pd.isna(vy) else vy) else y["web_name"]
        if cur and cur[0] == lead:
            cur[2] = gw
        else:
            cur = [lead, gw, gw]
            runs.append(cur)
    return " · ".join(f"<b>{html.escape(str(n))}</b> {'GW%d' % a if a == b else 'GW%d–%d' % (a, b)}"
                      for n, a, b in runs)


def matchup(x: pd.Series, y: pd.Series, gws: list[int], span: str) -> str:
    """Week by week, where the points come from, risk, and context for two players."""
    ncol = len(gws)
    cols = f"minmax(110px, 1.2fr) repeat({ncol}, minmax(64px, 1fr)) 64px"
    out = [MU_CSS, '<div class="mu">', "<h4>Week by week</h4>",
           f'<div class="mu-wk" style="grid-template-columns:{cols}"><div class="h"></div>']
    out += [f'<div class="h r">GW{g}</div>' for g in gws] + ['<div class="h r">Total</div>']
    for me, other in ((x, y), (y, x)):
        out.append(f'<div class="nm">{html.escape(str(me["web_name"]))}</div>')
        out += [f'<div class="fx r">{html.escape(str(me.get(f"fx_{g}") or "blank"))}</div>' for g in gws]
        out.append('<div class="fx r"></div>')
        out.append('<div class="lb">xPts</div>')
        for g in gws:
            a, b = me.get(f"xPts_{g}"), other.get(f"xPts_{g}")
            lead = pd.notna(a) and (pd.isna(b) or a > b)
            out.append(f'<div class="r {"lead" if lead else "v"}"><span>{_num(a, "{:.1f}")}</span></div>')
        out.append(f'<div class="r {"lead" if me["xPts_total"] > other["xPts_total"] else "v"}">'
                   f'<span>{me["xPts_total"]:.1f}</span></div>')
        lbl = _team_metric(me, gws[0])[0]
        out.append(f'<div class="lb">{lbl}</div>')
        out += [f'<div class="r v">{_team_metric(me, g)[1]}</div>' for g in gws] + ['<div></div>']
        out.append('<div class="lb">Plays 60+</div>')
        out += [f'<div class="r v">{_num(me.get(f"p60_{g}"), "{:.0%}")}</div>' for g in gws] + ['<div></div>']
    out.append("</div>")
    out.append(f'<div class="mu-sum">Ahead each week: {_who_leads(x, y, gws)}</div>')

    # Per game: what the projection is made of, in football units.
    if any(pd.notna(x.get(f"pg_{k}")) for k, *_ in PER_GAME):
        out.append(f"<h4>Per game · {html.escape(span)}</h4>")
        out.append(f'<div class="mu-tbl"><div class="h"></div><div class="h r">{html.escape(str(x["web_name"]))}</div>'
                   f'<div class="h r">{html.escape(str(y["web_name"]))}</div><div class="h r">Better</div>')
        for k, name, fmt, tie in PER_GAME:
            a_, b_ = x.get(f"pg_{k}"), y.get(f"pg_{k}")
            if pd.isna(a_) and pd.isna(b_):
                continue
            if pd.isna(a_) or pd.isna(b_) or abs(a_ - b_) < tie:
                who = "even" if pd.notna(a_) and pd.notna(b_) else ""
            else:
                first = (a_ < b_) if k == "team_concedes" else (a_ > b_)
                who = html.escape(str((x if first else y)["web_name"]))
            out.append(f'<div class="k">{name}</div><div class="r">{_num(a_, fmt)}</div>'
                       f'<div class="r">{_num(b_, fmt)}</div><div class="r d">{who}</div>')
        out.append("</div>")

    # Risk and context, side by side.
    def side(r):
        g0 = gws[0]
        mins = [r.get(f"p60_{g}") for g in gws if pd.notna(r.get(f"p60_{g}"))]
        rows = [("Plays 60+ (average)", _num(sum(mins) / len(mins) if mins else None, "{:.0%}")),
                (f"GW{g0} blank (≤2)", _num(r.get(f"p_blank_{g0}"), "{:.0%}")),
                (f"GW{g0} 10+", _num(r.get(f"p_haul_{g0}"), "{:.0%}")),
                (f"80% range, {span}", "–" if pd.isna(r.get("q10_total")) else
                 f"{r['q10_total']:.0f}–{r['q90_total']:.0f}"),
                ("Price", _num(r.get("price"), "£{:.1f}m")),
                ("Selected by", _num(r.get("ownership"), "{:.1f}%"))]
        tags = "".join(f'<span class="mu-tag">{t}</span>' for c, t in SETPIECE_TAGS if r.get(c) == 1)
        body = "".join(f'<div class="k">{k}</div><div class="r d">{v}</div>' for k, v in rows)
        return (f'<div><div class="mu-tbl" style="grid-template-columns:1fr 90px">'
                f'<div class="h">{html.escape(str(r["web_name"]))}</div><div class="h"></div>{body}</div>'
                f'<div style="margin-top:6px">{tags or "<span class=mu-tag>No set-piece duties</span>"}</div></div>')
    out.append("<h4>Risk and context</h4>")
    out.append(f'<div class="mu-cols">{side(x)}{side(y)}</div>')
    out.append("</div>")
    return "".join(out)
