# FPL Analytics Terminal: local FPL projections app

The owner uses this (any manager can: the Squad page asks for an FPL manager ID, keeps it in the `?team=` URL parameter and in `data/team_id.txt`, and nothing is hardcoded) to decide whom to sell and whom to buy. They want honest numbers for every player over the coming weeks, showing who really has an edge and who is a coin flip. They make the decisions; the app informs them. It does not plan transfers, and team news is theirs to follow.

They mostly come with questions about the numbers ("why is X so low"). The answer is in the data, not in football opinion. Look before explaining:

```bash
python3 scripts/explain.py Haaland        # parts per gameweek, range, and the inputs behind them
```

## How it fits together

`fpl` (`scripts/fpl`, linked from `~/.local/bin/fpl`) runs `scripts/update.py`, then opens the app on port 8501. The README is for other people using the app; keep it in step when how the app is used changes.

1. `src/fpl.py`: the FPL API (bootstrap, fixtures, every player's match history, your picks).
2. `src/matches.py`: **the per-match table**, one row per player and fixture, every season alike (`data/matches_<season>.parquet`; past seasons from vaastav, this one from the API). Everything else is computed from it.
3. `src/market.py`: betting odds (football-data.co.uk, `data/odds/`) to expected goals for and against in any coming fixture.
4. `src/model.py`: the model. Inputs are the player's means over his last 1/3/5/10/38 matches this season, his club's and the opponent's goals and xG, price, ownership, set-piece order and the market's expected goals. It predicts the parts of a score (minutes class, goals, assists, bonus, saves, DefCon; clean sheets and goals conceded come from the market) and adds them up.
5. `src/ranges.py`: a whole-match simulator, fed the model's chances of playing, for each player's range (80% range, chance of a blank and of 10+).
6. `src/pipeline.py`: decision rows for the next 8 gameweeks, prediction and simulation, writing `data/projections.parquet` (one row per player and gameweek), `data/projections.json`, and `data/draws.npz` (the simulator's 1,000 draws per player and gameweek, so the app can give an 80% range for any set of gameweeks the user picks). It refits when a gameweek has finished since the last fit (about 30 s).
7. `app.py`: reads that table and nothing else, plus your squad and selling prices from FPL. Pages: Squad (your 15; Replace lists who you can afford with the money FPL actually gives you for him (`fpl.selling_prices`: purchase price plus half the rise, rounded down) and without breaking the 3-per-club rule), Players (tiers by position; an "If they start" switch ranks on points if each plays 60+, from `if60`), Compare (any two players, or one against the average of the 8 regulars at his position closest in price, plus FPL's own forecast for the next gameweek, each player's actual per-90 numbers this season, and an "assume he starts" box per player), Fixtures (each fixture against the club's usual: goals for attackers, clean sheets for defenders). Pages are a segmented control, not st.tabs, which jump back to the first tab on every redraw. `src/board.py` renders the HTML; `src/tiers.py` groups players within noise (61% line in `models/tiers.json`, the owner's choice).

Training rows: `data/train_history.parquet` (frozen, 2024-25 to GW10 of 2026-27, the rows every result in `eval/DEVLOG.md` since 2026-12-12 was measured on) plus `data/snapshots/` (each run's decision rows; once played they become training rows). `data/projected/` keeps the table served at each deadline, for scoring later. Snapshots also carry FPL's own `ep_next` as a benchmark.

## Running things

- `fpl`, `fpl --refit`, `fpl stop`, `fpl log`. The app rereads the table when it changes.
- Tests: `python3 -m pytest -q tests`.
- Is a change better? `python3 eval/backtest.py` (each season held out; `--without team` for a paired test). Use `compare(fit_a, fit_b)` from Python for anything else. Write the rule for success in `eval/DEVLOG.md` before running it.

## Problems already hit

- **A feature that knows the answer.** Any input filled, dropped or chosen using the row's own match leaks who plays. Until 2026-11-17 an imputation did exactly that and the old model gave injured players almost no chance of playing. To check, compare the played share where an input is empty against where it is filled.
- **Players with no recent minutes** (injured, dropped) are projected from their form up to their last appearance and marked `if_fit`; those rows never go into training. A player with no minutes this season gets no projection.
- **Partly played gameweeks.** Only fixtures FPL marks `finished` or `finished_provisional` count as played.
- **Scoring a backtest.** Rank correlation depends on who is in the pool. Use the pool flag (available, and a regular or £7m+ or 10%+ owned) and add up a double gameweek's two fixtures before ranking, or the numbers are not comparable with `eval/DEVLOG.md`.
- **vaastav's `xP` is not a benchmark.** It is recorded after the gameweek. Use `ep_next` from the snapshots.
- **The FPL API and football-data.co.uk drop out now and then.** The update fails loudly and the app keeps the last table. The odds download falls back to `curl --resolve` when the macOS resolver fails on that host.
- **vaastav's 2025-26 file lists Kroupi and Gannon-Doak twice.** `matches.standardise` drops duplicate player-fixtures.
- **Goals start from the player's long-run share of his club's chances** (`long_run_share` in `src/model.py`; last season and this one, shrunk to the position average). Before this, the trees pulled every top attacker toward the average (held out, Salah 0.26 predicted vs 0.63 scored per full game). Isak and Salah are still about 0.15 short.

## Working here

- Public repo: github.com/aadumas-commits/fpl-analytics-terminal, branch `main`. Commit only when asked.
- It is a standalone project with its own history from 2026-12-16. The earlier code and its git history (bundle `git-history-before-2026-12-16.bundle`), caches and old datasets are in `~/OpenFPL-archive-2026-12-13/`, outside the repo.
- `data/` in git: the frozen training rows, past seasons' match tables and snapshots of past deadlines, so a fresh clone can fit the model. Generated each run and not in git: this season's matches, projections, draws, fitted models, `data/projected/`, `data/team_id.txt`.
- Don't kill processes by port without checking what they are: browser connections show up on 8501 too.
