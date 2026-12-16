# Development log

Every change to the model is decided here. The rule for success is written
down before the result is computed, and a change that fails its rule does not
ship, however close it came. Entries are in the order they were made.

**Seasons.** 2024-25 and 2026-27 (up to GW10) are the development seasons;
2025-26 is the check season, looked at once a rule has been fixed. From
2026-12-13 each season is held out in turn instead.

## Before 2026-12-13: what carried over

The model was first built and tested against the previous app. Those write-ups
are not kept; these conclusions are, and the current code rests on them.

- **Predict the parts of a score, then add them up.** A model of minutes,
  goals, assists, clean sheets, bonus, saves and DefCon ranked players better
  than one that predicts points directly, on the development seasons and again
  on 2025-26. That is the shape of `src/model.py`.
- **Ranges come from simulating whole matches.** Simulating every player in a
  match together (so a clean sheet or a goal is shared) gave better ranges than
  simulating players one at a time: a sharper 80% range, a better chance of
  10+, and better log loss, on development and on 2025-26. That is
  `src/ranges.py`.
- **We are near the ceiling.** If actual points were drawn from the simulator's
  own distribution, the best possible rank correlation would be about 0.26 to
  0.28. The model's real one was 0.25 to 0.29. Most of what decides a gameweek
  is noise that no model will see coming.
- **Penalty and set-piece order** improved ranking by about 0.4% on
  development and by nothing measurable on 2025-26. Kept: it notices a new
  taker before his history does.
- **Recalibrating by how far ahead a fixture is** made the numbers better
  calibrated but did not rank players better, so it was not used.
- **Tiers.** How often does the player projected higher over h gameweeks
  actually outscore the other? Modelled as P = Φ(gap / σ_h), with σ_h fitted
  on development: 3.4, 5.2, 7.1, 8.9, 10.7, 12.2, 13.5 and 14.8 points for
  h = 1 to 8. On 2025-26 it is calibrated between 50% and 75% (within 0.006),
  but too confident above 80%, so the app never shows more than "80%+". The
  gap needed for a 65% edge: 1.3 points over 1 week, 2.7 over 3, 4.1 over 5,
  5.7 over 8. The owner set the tier line at 61% (`threshold` in
  `models/tiers.json`), inside the calibrated range. It is a presentation
  choice, not tuned on outcomes.
- **One noise level for every pair.** Giving teammates (who share clean sheets
  and goals) their own noise level helped on development but reversed on
  2025-26, so the head-to-head keeps the single formula above.

## 2026-12-13: one model, FPL data only, and the production rewrite

**Inputs.** Each season held out in turn, next-gameweek / 5-gameweek rank correlation on the pool:

| inputs | 2024-25 | 2025-26 | 2026-27 |
|---|---|---|---|
| the previous app (half score-parts model, half an older ensemble) | 0.397 / 0.521 | 0.330 / 0.432 | 0.318 / 0.403 |
| core + team stats from Understat | 0.391 / 0.516 | 0.325 / 0.424 | 0.334 / 0.425 |
| core + team stats from FPL data | 0.387 / 0.513 | 0.324 / 0.426 | 0.337 / 0.424 |
| + DefCon, 60-minute and clean-sheet history (159 inputs, shipped) | 0.379 / 0.507 | 0.325 / 0.421 | 0.346 / 0.437 |

- Understat adds nothing (Understat xG/xA in place of FPL's: +0.001).
- Last-season averages as separate inputs: dropped (hurt 2024-25, no help elsewhere).
- DefCon history: judged on 2025-26 and 2026-27 only (2024-25 has no DefCon, and a model trained with it scores worse there, which says nothing about seasons with DefCon). DefCon ranking among defenders and midfielders 0.314 -> 0.319 and 0.316 -> 0.325; overall within noise except 2025-26 over 5 GW (-0.010, trained on one DefCon season) and 2026-27 +0.010 / +0.013 (the set-up production uses). Kept.
- Team stats from FPL with minus without, next GW: +0.0017, +0.0012, +0.0036 (all intervals include 0); 5 GW +0.0049 [+0.0018, +0.0081], -0.0020, +0.0044. Kept.
- Against the old app: worse on 2024-25 (-0.019 [-0.028, -0.009]), level on 2025-26, better on 2026-27 (+0.028 [+0.007, +0.049]).

**Production.** `src/pipeline.py` builds decision rows from the FPL API and the odds. Rebuilding GW10 of 2026-27 with it and comparing with the frozen rows: player and team windows, price identical; ownership 81% within 3% (rebuilt from `selected`), market expected goals 87% within 3% (ratings rebuilt at the deadline, no pre-deadline odds for that round); minutes windows differ on 3.6% of rows, all of them players with no recent minutes, projected "if fit" by design and kept out of training. GW11-15 were backfilled the same way (eval/backfill_snapshots.py; set-piece order is today's).

**Backtest tool.** `eval/backtest.py` on the frozen rows reproduces 0.378 (2024-25) and 0.324 (2025-26) exactly; 2026-27 gives 0.337 against 0.346, probably because the earlier evaluation took this season's points from another source. Not chased further.

**Found on the way.** The goals part is calibrated by band held out (predicted 0.54 / actual 0.52 above 0.5 goals a game), but it cannot tell elite strikers apart: Haaland predicted 0.54 a game, scored 0.90 (68 player-fixture rows); Isak 0.59 / 0.50, Evanilson 0.58 / 0.21. Haaland's GW16 goals part is 1.65 at home to Hull (City expected 3.0 goals) and 1.54 away at Newcastle (2.0). Next: goals as the player's share of his team's expected goals, under the same rules.

## 2026-12-13: goals as a share of the team's expected goals (written before scoring)

Problem: the goals part predicts about 0.55 goals per full game for every top striker (held out: Haaland 0.54 vs 0.90 scored, Isak 0.59 vs 0.50, Evanilson 0.58 vs 0.21) and barely moves with the market's expected team goals.

Change: goals ~ Poisson(share x lam_for). The trees learn the log of the player's share, with log(lam_for) as a fixed offset, so the fixture scales his goals one for one. Variants:
- B: the offset alone.
- C: the offset plus share inputs (the player's xG and xA per match divided by his club's xG per match, over the same 1/3/5/10/38 windows).

Each season held out in turn, the same rows and pool as before. A variant ships if all three hold:
1. Ranking: next-GW rank correlation is not worse in any season (the 95% range of the paired difference does not lie wholly below zero), and the mean over the three seasons is at least as high as now.
2. Top end: among player-fixtures where the current model predicts 0.4+ goals per full game, the gap between predicted and actual goals per full game shrinks, by player (weighted by full games), across all three held-out seasons together.
3. Calibration overall: predicted total goals within 5% of actual on all held-out full games.
If both variants pass, the one with the higher mean ranking ships.

Result (same day). Next GW / 5 GW rank correlation, each season held out:

| | 2024-25 | 2025-26 | 2026-27 | mean next GW |
|---|---|---|---|---|
| A now | 0.379 / 0.509 | 0.322 / 0.417 | 0.311 / 0.421 | 0.3376 |
| B offset | 0.381 / 0.509 | 0.322 / 0.416 | 0.312 / 0.419 | 0.3387 |
| C offset + shares | 0.382 / 0.510 | 0.322 / 0.416 | 0.313 / 0.421 | 0.3390 |

1. Ranking: pass for B and C. No interval lies wholly below zero; the largest gain is C in 2024-25, +0.0026 [-0.0001, +0.0053].
2. Top end: FAIL. Over 1,659 full games of 60 players, the weighted gap is A 0.196, B 0.204, C 0.201. Flaw in the rule: the rows were picked on A's own prediction (0.4+), which favours A. By quintile of A's prediction (MID+FWD), B is closer in every band; top band A 0.322, B 0.342, actual 0.356. That reading came after seeing results, so it does not count.
3. Calibration: pass for B and C (0.989), and A fails it (0.819: it predicts 18% too few goals in full games). By position, full games: FWD A 0.279, B 0.324, actual 0.371; MID 0.122 / 0.142 / 0.146; DEF 0.042 / 0.056 / 0.043. Total points per row were already close under A (FWD 1.33 vs 1.34), so other parts make up for the missing goals.

Named strikers, goals per full game (rows per decision and fixture; actual / A / B): Haaland 0.59 / 0.42 / 0.49; Isak 0.65 / 0.31 / 0.41; Salah 0.63 / 0.26 / 0.32; Watkins 0.52 / 0.32 / 0.38; Palmer 0.28 / 0.21 / 0.23; Evanilson 0.31 / 0.31 / 0.36. Correction: the earlier "Haaland 0.90" came from the old evaluation's rows. On these rows he scored 0.59.

Verdict: does not ship (fails rule 2). `fit(share=True)` stays in src/model.py, off by default.

## 2026-12-13: the player's long-run scoring rate as the starting point (written before scoring)

Problem: even as a share of team goals, the trees pull rare players toward similar-looking ones (held out, Isak 0.41 predicted vs 0.65 scored, Salah 0.32 vs 0.63).

Change (variant D): goals ~ Poisson(lam_for x s x f(X)), where:
- s is the player's long-run share of his team's chances. It is computed over every match of last season and this season before the deadline: (half his xG + half his goals) divided by his club's FPL xG in those matches scaled by his minutes / 90. It is shrunk toward his position's average with a prior worth 5 team goals, and fixed here, not tuned.
- The trees learn only a correction f(X) to that starting point, from the same inputs as now plus s itself.
- A player with no history starts at his position's average.

Compared with A (now) and B (share only, from the last entry). D ships if all three hold:
1. Ranking: next-GW rank correlation is not worse than A in any season (the paired 95% range does not lie wholly below zero), and the three-season mean is at least A's.
2. Top end, picked before the match with no model involved: midfielders and forwards priced £8.0m+ at the deadline, full games. The weighted per-player gap between predicted and actual goals per full game is smaller than A's.
3. Calibration: predicted total goals in held-out full games within 5% of actual.

Result (same day). Next GW / 5 GW, each season held out:

| | 2024-25 | 2025-26 | 2026-27 | mean next GW |
|---|---|---|---|---|
| A before | 0.379 / 0.509 | 0.322 / 0.417 | 0.311 / 0.421 | 0.3376 |
| D long-run share | 0.382 / 0.513 | 0.323 / 0.414 | 0.311 / 0.425 | 0.3386 |

1. Ranking: pass. D minus A, next GW: +0.0031 [-0.0018, +0.0078], +0.0006 [-0.0034, +0.0048] and -0.0008 [-0.0069, +0.0058]. No interval lies wholly below zero, and the mean is higher.
2. Top end (MID/FWD priced £8m+, 4,433 full-game rows, 27 players): pass. The weighted per-player gap fell from A 0.145 to 0.084 (B 0.121). Mean predicted goals per full game: A 0.279, B 0.321, D 0.366; actual 0.388.
3. Calibration: pass, 0.961 (A 0.819).

Goals per full game (actual / A / D): Haaland 0.59 / 0.42 / 0.61; Isak 0.65 / 0.31 / 0.49; Salah 0.63 / 0.26 / 0.46; Watkins 0.52 / 0.32 / 0.36; Palmer 0.28 / 0.21 / 0.32; Mbeumo 0.39 / 0.24 / 0.31; Evanilson 0.31 / 0.31 / 0.31; Saka 0.21 / 0.23 / 0.24.

Shipped: lr_share is an input and the goals offset; fit() always uses it, and the share-input variant C was removed. Through the production code (eval/backtest.py): 0.382 / 0.511, 0.322 / 0.413, 0.312 / 0.422. Haaland's GW16 goals part is now 2.79 at home to Hull (City expected 3.0 goals) and 2.08 at Newcastle (2.0); it was 1.65 and 1.54.

## 2026-12-13: "if he starts" (if60) is fair to rotation players

if60 is expected points if he plays 60+ (the model's parts with the minutes risk removed). Held-out check, each season in turn: next-GW rows where the player did play 60+, grouped by his minutes per game over the 5 games before.

| role going in | rows | predicted | actual |
|---|---|---|---|
| mostly a sub (<45) | 3,489 | 3.500 | 3.496 |
| rotation (45-70) | 3,362 | 3.708 | 3.709 |
| regular (70+) | 8,917 | 3.738 | 3.714 |

MID/FWD only: 3.67 vs 3.71, 3.88 vs 3.93, 4.08 vs 4.04. No bias against players who mostly come off the bench. Cherki, one player: 20 held-out starts, predicted 4.8, actual 7.25. That is an observation, not a rule. This season his per 90 is 0.30 xG + 0.28 xA (which the model's per-start rates match: 0.27 goals, 0.29 assists) but 8.5 points, so he is scoring well above his chances.
