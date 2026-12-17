# EuroLeague Fantasy Optimizer

Projection and optimisation engine for the EuroLeague Fantasy Challenge. It
estimates each player's **expected fantasy score** for the coming rounds and
then solves, under the game's real rules and your credit budget, either

- **standard round**: the best transfers from your squad (4 per round, a coach
  change counting as one), or
- **reset round**: the best complete squad and head coach from scratch.

It then plans how to **play the round**: who starts, who waits on the bench
for a later game day, who captains, and what to change between game days.

The point is not to rank players by last week's PIR. It is to work out where the
market and the crowd are wrong: a 3.5-credit centre whose starter just went down,
against a favourable opponent, in a game his team is expected to win but not run
away with.

```bash
pip install -e .
elfantasy demo          # full pipeline on synthetic data, no network, no keys
elfantasy lineup --sample   # roster + lineup + Turn plan on the same data
```

---

## What it actually models

Every arrow below is a real term in the code, not a wish list.

```
                    ┌──────────────────────────────────────────────┐
   EuroLeague feeds │ schedule · results · box scores · rosters     │
   injury sources   │ manual YAML · JSON feed · HTML (opt-in)       │
   bookmakers       │ moneyline · spread · total · player props     │
   fantasy game     │ prices · ownership · your squad               │
                    └───────────────────┬──────────────────────────┘
                                        │
             ┌──────────────────────────┼──────────────────────────┐
             ▼                          ▼                          ▼
      ┌────────────┐            ┌──────────────┐           ┌──────────────┐
      │  MINUTES   │            │    RATES     │           │   CONTEXT    │
      │ depth chart│            │ per-minute   │           │ home/away    │
      │ absences   │            │ PIR component│           │ rest days    │
      │ blowout    │            │ EB shrinkage │           │ opp vs pos   │
      │ return ramp│            │ usage shift  │           │ pace, total  │
      └─────┬──────┘            └──────┬───────┘           └──────┬───────┘
            └──────────────────────────┼──────────────────────────┘
                                       ▼
                        E[PIR] = P(play) × minutes × rate × context × synergy
                                       │
                          blended (inverse-variance) with
                          market-implied PIR from de-vigged props
                                       ▼
                      value_i = Σ_r γ^r · E[PIR]_{i,r}     (multi-round)
                                       ▼
                    ┌──────────────────────────────────────┐
                    │  MILP (CBC): budget · positions ·    │
                    │  club cap · ≤ k transfers · risk     │
                    └──────────────────────────────────────┘
```

### 1. Minutes come first

Minutes are the highest-leverage input, and they are where the edge is.
[`features/minutes.py`](src/elfantasy/features/minutes.py) builds a depth chart
per club from recency-weighted minutes shrunk toward a rank prior, then:

- **Absence redistribution.** An absent player's minutes are reallocated to
  team-mates, weighted by position overlap, depth-chart rank and remaining
  headroom. A missing starting centre mostly frees *centre* minutes, and the
  backup — not the star guard — absorbs them.
- **Usage transfer** ([`features/rates.py`](src/elfantasy/features/rates.py)).
  The beneficiary does not just play more minutes, he shoots more *per minute*.
  Shots, assists, turnovers and free throws shift; steals and blocks do not.
  Skipping this systematically under-projects exactly the players you want to
  find.
- **Blowout risk.** Garbage time is derived from the spread:
  `garbage = clip(slope · (|spread| − threshold), 0, cap)`. Starters lose those
  minutes, the end of the bench gains them. This is why "cheap player, team wins
  easily" is *not* automatically good — and why a value big on a team favoured
  by 4 is worth more than the same big on a team favoured by 18.
- **Return ramp** for players just back from injury.

### 2. Rates are estimated component-wise

PIR is linear in its parts:

```
PIR = (PTS + REB + AST + STL + BLK + FD) − (missed FG + missed FT + TO + BLKA + PF)
```

so [`projection/pir.py`](src/elfantasy/projection/pir.py) models each component
separately. Two payoffs: components respond differently to context (rebounds
scale with pace and vacated boards; turnovers with usage), and — crucially —
**a market-implied PIR can be assembled from points/rebounds/assists props**,
which books actually offer, instead of requiring a PIR line, which they mostly
do not.

Rates are recency-weighted (EWMA, configurable half-life) and shrunk toward a
positional prior with weight expressed in minutes played, so three good games do
not out-project a proven starter.

### 3. Context multipliers

[`features/context.py`](src/elfantasy/features/context.py) applies venue, rest
days, opponent defence *versus that position*, game pace and the team's implied
scoring environment. Personal home/away splits are shrunk hard toward the league
factor — over ten games a split is mostly noise, and an unshrunk one will
confidently tell you a good player is unplayable on the road.

### 4. Team-mate synergy

[`features/synergy.py`](src/elfantasy/features/synergy.py) estimates
with-or-without-you effects two ways: game-level WOWY, and a ridge regression of
per-minute PIR on team-mate availability that controls for simultaneous
absences. This is the *opposite* sign to usage transfer — a roll man loses when
his pick-and-roll guard sits — and both effects apply at once.

### 5. The market

[`projection/market.py`](src/elfantasy/projection/market.py) implements the
standard bookmaking toolkit:

| Function | What it does |
|---|---|
| `devig(prices, method)` | Multiplicative, additive, power, or **Shin** (default) |
| `two_way_prob` | Fair win probability from a moneyline pair |
| `implied_team_totals` | Splits a total by the spread into expected team scores |
| `spread_to_win_prob` | Normal margin model, σ re-fittable from history |
| `prop_to_mean` | Inverts a prop line into the mean of the statistic |

Prop inversion is exact rather than hand-waved. For counting stats a Poisson is
solved numerically for λ such that `P(X ≥ ⌈line⌉) = p`; half-integer lines mean
no continuity correction is needed. For points and PIR a normal is used, and
`μ = line + σ·z(p)`.

Model and market are then combined by **inverse-variance weighting**, with the
market's variance scaled by how much of the player's PIR its props actually
cover. One assists prop nudges the projection; a full points/rebounds/assists
set dominates it. Rounds the market has not opened yet fall back cleanly to the
Elo/pace ratings in [`features/ratings.py`](src/elfantasy/features/ratings.py).

### 6. The multi-round horizon

This is the "coach B has three easy games so I will not have to transfer him out
again" requirement, and it needs no special case:

```
value_i = Σ_r γ^r · E[PIR]_{i,r}
```

with `γ = 0.55` over 3 rounds by default. A player with one great fixture and
then a brutal run scores below a slightly weaker player with three good ones.
Raise `γ` to plan further ahead, drop it to 0 for a pure one-round answer.

### 7. The optimiser

A mixed-integer linear program solved with CBC (bundled with PuLP — nothing to
install).

**Reset round** — [`optimize/squad.py`](src/elfantasy/optimize/squad.py):

```
maximise   Σ x_i (V_i − λ·Var_i) + bank_bonus · leftover
s.t.       Σ x_i · price_i ≤ budget
           Σ x_i = squad_size
           pos_min_p ≤ Σ_{i∈p} x_i ≤ pos_max_p
           Σ_{i∈club c} x_i ≤ max_per_club
           x_i ∈ {0,1}
```

**Standard round** — [`optimize/transfers.py`](src/elfantasy/optimize/transfers.py)
adds buy/sell variables with two details that are easy to get wrong:

- **Selling funds buying.** The constraint is `spend ≤ bank + Σ sell_price_i`,
  not `spend ≤ bank`. Treating it as a fixed budget makes the optimiser far too
  timid.
- **Transfer friction.** Without a small per-transfer penalty the solver burns
  all four transfers to gain 0.3 points, spending flexibility you want next
  round.

Greedy points-per-credit is *provably* wrong here — the budget makes this a
multi-dimensional knapsack, and greedy will not spend down to a premium player
even when the leftover credits cannot be used better. CBC solves a realistic
200-player instance in well under a second.

Risk is handled mean-variance: because `x` is binary, `Σ x_i·Var_i` is the squad
variance under independence, so the objective stays linear. Set `--risk` above 0
to prefer floor over ceiling.

These two optimisers treat all ten roster spots as equal. The game does not,
which is what the next section is for.

### 8. Lineups, Turns and prices

The real game ([`config/rules.yaml`](config/rules.yaml)):

- **Squad:** 100 credits buy 4 guards, 4 forwards, 2 centres **and a head
  coach**, with up to 6 players per club.
- **Scoring slots:** the starting five (in one of the formations 2-2-1, 1-2-2,
  2-1-2, 1-3-1 or 3-1-1) and a sixth man score 100%. The other four score
  **50%**. The captain, picked from the starting five, scores **double**.
- **Player score:** PIR plus **10% when his team wins**.
- **Coach score:** +10 / +20 / +25 for wins by 1–10 / 11–20 / 21+ points, and
  −5 / −10 / −20 for losses by the same margins.

**The lineup MILP** ([`optimize/lineup.py`](src/elfantasy/optimize/lineup.py))
chooses the roster *for* a lineup: roster, starters, sixth man, bench, captain
and coach in one model. It knows two bench slots return half, so it can afford
a premium captain. Given your squad, it solves for transfers instead, with
sales funding purchases and a coach change counting against the cap.

**Turns** ([`optimize/turns.py`](src/elfantasy/optimize/turns.py)). A round
spans several game days. Between them you may swap a player who has already
played for one who hasn't, and move the captaincy to someone who hasn't
played. That makes every later-day player an option:

- **Bench later-day players before day one.** Afterwards they replace
  whichever day-one player *actually* scored worst. That's never worse than
  starting them, which fixes in advance who sits.
- **Captain a day-one starter.** If he flops, move the armband to a later-day
  starter. The captain's value becomes `max(actual day-one score, later
  player's expectation)`.

A static MILP can't see either effect, so the simulator plays the round
thousands of times:

- **Correlated games:** one margin draw per fixture moves both teams' players
  together, and decides win bonuses and coach points.
- **Coach's-decision DNPs** for fringe players, on top of injury risk.
- **The best legal promotion and captain plan** in every simulation, chosen on
  actual day-one scores and expected later ones.

On the 2026-27 Round 1 team the Turn moves were worth about **+8 points** over
the best fixed lineup.

**Prices** move after every game, by ±0.1 credit per 2 points above or below
the player's current price, never below 4.0. The simulator values the expected
change at the MILP's shadow price of a credit, and values credits left in the
bank. That's why a 4.0-credit backup can beat a 4.5-credit one with the same
projection: if either sits out, only the 4.5 loses value.

---

## Usage

```bash
elfantasy demo                          # synthetic league, no network
elfantasy sync --prices data/prices.csv --injuries examples/injuries.yaml
elfantasy project --round 12 --top 30
elfantasy explain "Player 042"          # every term behind one number
elfantasy lineup                        # reset round: roster, lineup, Turn plan
elfantasy lineup -s examples/my_squad.yaml    # standard round: transfers + plan
elfantasy lineup --thorough --credit-value 3  # slower search; credits compound
elfantasy squad --budget 100            # squad only, no lineup rules
elfantasy transfers -s examples/my_squad.yaml -k 4   # ditto, with the ladder
elfantasy value                          # best points per credit
elfantasy fixtures                       # schedule difficulty over the horizon
```

`elfantasy lineup` is the main command. It prints the lineup to set before
day one and what happens to each player in simulation, then the after-day-one
rule in plain terms: *"bring on X for the lowest-scoring day-one field player
if that player scored under 16"*, and *"if the captain scored under 17, move
the armband to Y"*.

`elfantasy explain` is the one to reach for when a number surprises you. It
prints the minutes build-up, every context multiplier, and the model/market
blend that produced the number.

### The season workflow

The 2026-27 season is run round by round with `elfantasy season`, from
hand-researched inputs committed as YAML under
[`seasons/2026-27`](seasons/2026-27) (injuries, betting lines, eye-test notes)
plus a git-ignored file with your squad, bank and the app's prices:

```bash
elfantasy season fetch                  # schedule + box scores of finished rounds
elfantasy season project --round 5      # projections for Rounds 5-7
elfantasy season plan --round 5         # transfers, lineup, Turn plan
elfantasy season compare --round 5      # named plans head to head
elfantasy season backtest               # every finished round, chronologically
elfantasy season archive --lines 5      # snapshot odds, news, prices, play-by-play
```

`season archive` keeps dated copies of everything a later backtest might want,
in the data dir under `archive/`. Each response is stored exactly as received.
Parsed rows go into JSON-lines tables:
- **odds_lines:** EuroLeague and domestic-league moneylines, opening and closing.
- **odds_markets:** EuroLeague over/under and handicap consensus.
- **injuries:** the injury tracker.
- **news:** RotoWire items.
- **prices_public:** the public fantasy price list. The last capture before a
  round prices that round's buys (names matched to the pool's); a replay of an
  earlier round never sees a later list. A capture that still shows the previous
  round's prices (the list is updated some days after the app) is skipped, and
  those prices stay estimates.
- **tips:** Basketball Sphere's "best picks" for each round (names, clubs and
  prices only), re-read until the round is over.

It also saves the EuroLeague play-by-play and shot data of every finished game,
and a dated copy of every projection run.

`season project` and `season plan` end with those picks set against our
forecast, flagging any we rank outside the top 15 at the position: a prompt to
check the news before locking the team. `season backtest` scores a bump for
their picks, recent form, and the two together as candidates. Each pick is
timed against the round's first tip-off: archived by us before it, dated before
it by the publisher (archived later), or edited after it. The bump is scored on
every pick (exploratory only) and on picks known before tip-off; verified
pre-deadline copies start with Round 13. No bump feeds the projections or the
planner.

`elfantasy domestic collect` adds the domestic-league box scores of the clubs three
free sources cover: Spain (Barcelona, Baskonia, Real Madrid, Valencia), Israel
(Maccabi and Hapoel Tel Aviv) and Lithuania (Žalgiris). It runs incrementally, keeps
every response with its provenance, records failed, unfinished and missing games
as such, quarantines box scores that fail its checks, and matches each domestic
player to a EuroLeague player registered with that club; each game counts only if
he was registered there on its date (`elfantasy domestic status` lists what is
unresolved). The opt-in `elfantasy experiment domestic` experiment uses it; see
[`experiments/domestic-v1`](experiments/domestic-v1/README.md), which is in a
frozen forward test from Round 15. Nothing feeds the production model.

Its model starts from a preseason prior (last season, opening prices, named
role evidence), updates on every game played, and calibrates against
re-projections of every past round made with only the information available
then. Any past round can be re-run exactly. See the
[season README](seasons/2026-27/README.md) for the weekly routine.

The original Round 1 scripts in [`scripts/round1_2026`](scripts/round1_2026)
are kept as a worked example; the season workflow supersedes them.

### The transfer ladder

`elfantasy transfers` shows the best plan for 0, 1, 2 … *k* swaps and the
**marginal** gain of each. The fourth transfer is almost always worth a fraction
of the first, and seeing that laid out is usually what changes the decision.

### Getting your data in

The only input the tool cannot derive is **prices**, and availability is the one
that matters most:

```bash
elfantasy price-template -o data/prices.csv   # pre-filled with ids and names
```

The price CSV also takes **head coaches** (position `HC`) and an optional
`minutes` column. Use that for a stated estimate from preseason reporting (e.g.
"~13 minutes"): it replaces the model's baseline and is never trimmed.

Then keep [`examples/injuries.yaml`](examples/injuries.yaml) current. The league
publishes an injury report article before each round, but there is no injury
*feed*, and several clubs file late. So this file, holding what you read in
the official report or a press conference an hour ago, is genuinely the
highest-value data in the pipeline. `elfantasy` will warn you loudly when it
is empty rather than quietly assuming everyone is fit.

Odds are optional. Set `ODDS_API_KEY` for [The Odds API](https://the-odds-api.com),
or paste lines into a CSV (`--odds-csv`, `--props-csv`) from any book.

---

## Configuration

Two YAML files, both read verbatim — no rule is hard-coded.

- [`config/rules.yaml`](config/rules.yaml) — budget, roster, formations, bench
  and captain weights, coach scoring, win bonus, transfers, the price rule.
- [`config/model.yaml`](config/model.yaml) — every model hyper-parameter, each
  commented with what it does.

> `rules.yaml` encodes the **2026-27** rules, checked against the official rules
> pages on 23 Sep 2026. Check it again each season: the game changes, and this
> project is not affiliated with EuroLeague Basketball.

---

## Honest limitations

- **Availability data is the weak link.** No official injury feed exists, only
  per-round report articles, and clubs file late. The manual YAML provider is
  first in the trust order for that reason.
- **Public feeds are undocumented** and change shape between seasons. The
  adapters in [`data/euroleague.py`](src/elfantasy/data/euroleague.py) are
  written defensively and skip records they cannot parse; if a fetch goes empty,
  that file is what needs fixing, not the model.
- **Priors are seeded, not fitted from a full history.** `POSITION_PRIORS` and
  the dispersion table are reasonable starting values. Re-fit them on your own
  data before treating the absolute numbers as calibrated.
- **Same-game correlation.** The Turn simulator draws one margin per fixture,
  so teammates and opponents move together. The squad-only optimisers' variance
  term still assumes independence.
- **The price rule is a rule of thumb.** The official formula is undisclosed.
  Coach price changes are not modelled.
- **Re-planning values later Turns at their expectation.** In a three-day
  round the decision after day 1 does not count the option value of the
  decision after day 2, so such rounds are slightly undervalued.
- **Synergy needs data.** In a 34-round season most pair effects will be shrunk
  nearly to zero, which is the correct behaviour but means the term rarely moves
  a projection early in the season.
- **No ownership/differential strategy.** The optimiser maximises expected
  points, not rank in a league where everyone owns the same three players.

## Scraping and terms of service

Only the manual availability provider is enabled by default. The HTML scraper is
a configurable tool, not a set of shipped targets — check a site's terms of
service and `robots.txt` before pointing it anywhere, and prefer official or
licensed feeds. The HTTP client caches on disk, throttles per host, and
identifies itself. The season archive's sources (BetExplorer, Basketball
Sphere, RotoWire, the EuroLeague live API) allowed this access in robots.txt
when it was written; check them again before reusing it.

## Development

An optional [OddsPapi player-prop experiment](experiments/oddspapi-v1/README.md)
adds market data to the season projections, with exact own-model fallback and
separate coverage, projection, planning and evaluation outputs. It is run with
`elfantasy experiment oddspapi ...`; the normal season workflow stays the baseline.

A separate [independent hierarchical experiment](experiments/hierarchical-v1/README.md)
fits minutes, shooting opportunities/efficiency and PIR components using two
historical seasons. `elfantasy experiment hierarchical ...` provides chronological
evaluation and three-model comparisons; it does not replace either existing model.

An opt-in [news and minutes experiment](experiments/news-minutes-v1/README.md)
archives reviewed interviews, local reporting and forum evidence, then tests
specific availability/rotation statements on top of the hierarchical model.
`elfantasy experiment news ...` keeps its forecasts/plans separate; lexical
sentiment is diagnostic and generic praise never creates a minutes boost.

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
mypy src
```

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). The highest-value
areas are listed in [docs/roadmap.md](docs/roadmap.md); a working injury adapter
and a proper backtest harness are top of the list.

## License

MIT — see [LICENSE](LICENSE).

Not affiliated with, endorsed by, or connected to EuroLeague Basketball. Club
codes are used descriptively. Nothing here is betting advice.
