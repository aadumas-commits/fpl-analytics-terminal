"""Tier board HTML."""
import pandas as pd

from src import tiers
from src import board as tier_board


def _df():
    rows = [("Gabriel", "Gabriel dos Santos Magalhães", "Arsenal", 8.2, 1, None, None, 23.9),
            ("Jacquet", "Jeremy Jacquet", "Liverpool", 5.2, 2, "Gabriel", 0.611, 20.8),
            ("Silva", "António Silva", "Bournemouth", 5.2, 2, None, None, 20.6)]
    d = pd.DataFrame(rows, columns=["web_name", "name", "team", "price", "tier", "break_from", "break_p", "xPts_total"])
    d["player"] = d["web_name"]
    d["xPts_16"], d["q10_total"], d["q90_total"] = [4.8, 3.8, 4.6], [5, 4, 4], [40, 35, 34]
    d["p_haul_16"], d["p_blank_16"] = [0.07, 0.05, 0.08], [0.42, 0.39, 0.31]
    return d


def test_board_has_tiers_divider_and_escapes():
    h = tier_board.board(_df(), [16, 17, 18], {"Arsenal": "ARS"}, tiers.label)
    assert h.count('class="tb-tier"') == 2
    assert "<b>Gabriel</b> outscores <b>Jacquet</b> 61%" in h
    assert "GW16–18" in h and "ARS" in h and "LIV" in h        # unknown short name falls back


def test_board_row_cap_notes_hidden_rows():
    h = tier_board.board(_df(), [16], {}, tiers.label, max_rows=2)
    assert h.count('class="tb-row"') == 2 and "1 more in this tier" in h


def test_xy_card():
    h = tier_board.xy_card("Gabriel", 23.9, "Jacquet", 20.8, 0.611, "GW16–20", "a real edge", tiers.label)
    assert "61%" in h and "width:61.1%" in h and "3.1 points apart" in h


def test_matchup_sections_and_leads():
    base = {"position": "DEF", "price": 5.0, "ownership": 10.0, "q10_total": 10, "q90_total": 30,
            "p_blank_16": 0.4, "p_haul_16": 0.06, "pen1": 0, "pen2": 0, "fk1": 0, "corner1": 1}
    x = pd.Series({**base, "web_name": "Gabriel", "xPts_16": 4.8, "xPts_17": 3.0, "xPts_total": 7.8,
                   "fx_16": "MUN (H)", "fx_17": "CRY (A)", "cs_16": 0.39, "cs_17": 0.43, "p60_16": 0.9, "p60_17": 0.88,
                   "pg_minutes": 84.0, "pg_goals": 0.12, "pg_clean_sheet": 0.41})
    y = pd.Series({**base, "web_name": "Jacquet", "xPts_16": 3.8, "xPts_17": 4.1, "xPts_total": 7.9,
                   "fx_16": "TOT (H)", "fx_17": "HUL (A)", "cs_16": 0.33, "cs_17": 0.41, "p60_16": 0.9, "p60_17": 0.89,
                   "pg_minutes": 86.0, "pg_goals": 0.05, "pg_clean_sheet": 0.37, "corner1": 0})
    h = tier_board.matchup(x, y, [16, 17], "GW16–17")
    for s in ("Week by week", "Per game", "Risk and context", "MUN (H)", "39%", "Corners"):
        assert s in h
    assert "<b>Gabriel</b> GW16 · <b>Jacquet</b> GW17" in h        # who leads which week
    assert '<div class="k">Goals</div><div class="r">0.12</div><div class="r">0.05</div><div class="r d">Gabriel</div>' in h
    assert '<div class="k">Minutes</div><div class="r">84</div><div class="r">86</div><div class="r d">Jacquet</div>' in h


def test_flat_board_marks_and_flags():
    d = _df().assign(flag=["", "if fit · injured", ""], news=["", "Knee - 75%", ""])
    h = tier_board.board(d, [16], {}, tiers.label, flat="Defenders", mark="Jacquet", header=False)
    assert "Defenders" in h and "TIER" not in h and "tier 2" in h
    assert h.count("tb-me") == 2 and "if fit · injured" in h and "Knee - 75%" in h   # css rule + the row
    assert 'class="tb-head"' not in h
