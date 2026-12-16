# FPL Analytics Terminal

Expected Fantasy Premier League points for every player and every fixture in
the next eight gameweeks, built for one decision: **whom to sell and whom to
buy.**

It runs on your own computer. Paste in any FPL manager ID and it shows that
squad next to everyone else in the game.

## The idea

**Most of FPL is noise.** A gameweek turns on a few chances going in or not,
and no model sees that coming. Most claims that one player "is better" than
another are made inside that noise. This app is built to tell the difference
between **a real edge and a coin flip**, so you don't spend a transfer, or a
-4, on a coin flip.

**Honest numbers, not opinions.** Every projection comes from data: FPL's own
match statistics and the betting market. No pundits, no eye test, no hype. If
a number looks wrong, the reason is in the data, and `scripts/explain.py`
shows it. The number is not adjusted to look more sensible.

**Ranges, not just a number.** Next to each projection is what could
realistically happen: an 80% range, the chance of a blank and the chance of
10+ points. Two players on the same average can be very different picks.

**You make the decisions.** The app does not choose your transfers, your
captain or your chips, and it does not follow team news. That part is yours.
It gives you the clearest picture it can and leaves the call to you.

**Evidence before every change.** A change to the model ships only if it beats
the current model on seasons it was not trained on, by a rule written down
before the test is run. The record of every test, including the ones that
failed, is in [`eval/DEVLOG.md`](eval/DEVLOG.md).

## How to use it

Run it before each deadline. On every page you choose which gameweeks to look
at (the next five by default). Choose the ones your plan covers: one week for
a short-term move, five to eight for a long-term transfer.

**Squad.** Paste your FPL manager ID (the number in your team's link on the
FPL site, `fantasy.premierleague.com/entry/<ID>/event/<GW>`), or the whole
link. The app remembers it for next time. You see your 15 with their projected
points, range and tier. **Replace** takes one of your players and lists who
could come in. The list only includes players you can afford with the money
FPL would actually give you for him (purchase price plus half the rise) and
who don't break the three-per-club rule.

**Players.** Every player by position, grouped into **tiers.** Players in the
same tier are within noise of each other: over the gameweeks you chose, the
leader would outscore them less than 61% of the time. Swapping one for another
inside a tier is a coin flip. A transfer is worth making when it moves you up
a tier. The **If they start** switch ranks players on what they would score if
they played 60+ minutes, for rotation players whose numbers are pulled down by
benchings. Whether they will start is your call, from the team news.

**Compare.** Any two players side by side, with a verdict: **a coin flip, a
slight lean, a real edge or a strong edge**, from how often the higher one
would actually outscore the other. Below it are the projected points per
gameweek, the ranges, FPL's own forecast for the next gameweek, and each
player's actual per-90 numbers this season. You can also
compare one player against the average of the eight regulars at his position
closest to him in price, to check whether he's worth his price.

**Fixtures.** Each club's coming fixtures measured against the club's usual
level: goals for attackers, clean sheets for defenders.

When a number surprises you, ask why before acting on it:

```bash
python3 scripts/explain.py Haaland   # each part of his projection per gameweek, and the inputs behind it
```

## Setup

Needs Python 3.10 or newer. On macOS or Linux:

```bash
git clone https://github.com/aadumas-commits/fpl-analytics-terminal.git
cd fpl-analytics-terminal
pip install -r requirements.txt
scripts/fpl          # fetch the latest data, fit the model if needed, open the app
```

The first run downloads this season's matches and fits the model, which takes about a minute. Later runs refit only after a
gameweek has finished. To have `fpl` work from anywhere:

```bash
ln -s "$PWD/scripts/fpl" ~/.local/bin/fpl
```

`fpl stop` stops the app, and `fpl log` shows its log. Without the launcher, run
`python3 scripts/update.py`, then `streamlit run app.py`.

## How it works

1. **Data.** Every player's match history comes from the FPL API, plus past
   seasons from [vaastav's FPL archive](https://github.com/vaastav/Fantasy-Premier-League).
   Betting odds come from [football-data.co.uk](https://www.football-data.co.uk).
   The data is turned into one table, with a row for each player and match.
2. **Model** (`src/model.py`). Instead of predicting points directly, it
   predicts each part of a score: minutes, goals, assists, bonus, saves and
   DefCon. Clean sheets and goals conceded come from the betting market's
   expected goals. A striker's goals start from his long-run share of his
   club's chances, so the fixture scales them.
3. **Ranges** (`src/ranges.py`). Each match is simulated 1,000 times with all
   its players together, so a clean sheet or a goal is shared the way it is
   on the pitch.
4. **Tiers** (`src/tiers.py`). How often the higher-projected player actually
   outscores the other was measured over three seasons. That sets how big a
   gap must be before it counts as an edge.

The model keeps learning. Every run saves the inputs it projected from, and
once those games are played they become training data.

## Checking a change

```bash
python3 -m pytest -q tests
python3 eval/backtest.py   # each season held out in turn
```

Write the rule for success in `eval/DEVLOG.md` before running the test.

## License

MIT. See [LICENSE](LICENSE). The bundled fonts, JetBrains Mono and Inter, are
under the SIL Open Font License. Data belongs to its sources: the Premier
League (FPL), vaastav/Fantasy-Premier-League and football-data.co.uk.
