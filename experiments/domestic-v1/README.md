# domestic-v1: domestic participation, minutes and workload

Opt-in experiment. The production season model never reads domestic data; this
experiment writes only to `<data dir>/cache/seasons/<season>/experiments/domestic-v1/`.

## Data

`elfantasy domestic collect` gathers the domestic box scores of the EuroLeague clubs
three free sources cover (verified on real 2026-27 games):

| League | Source | EuroLeague clubs | Notes |
|---|---|---|---|
| Spain, Liga ACB | api2.acb.com (the website's public client key, kept in `private/acb.key`) | BAR, BAS, MAD, PAM | edition 91 = 2026-27; whole-game rows are `quarter == 0` |
| Israel, Winner League | basket.co.il ASMX feed | TEL, HTA | `cYear` = season end year; whole minutes; team/player ids are per-season registrations |
| Lithuania, LKL | lkl.lt game pages and box-score API | ZAL | game ids run in one block per season; cup (KMT) games labelled from the results page |

Every other EuroLeague club is uncovered: its players keep the baseline forecast.
Responses are cached with URL, retrieval time, SHA-256 and parser version; a changed
box score keeps both revisions. Missing or failed box scores, unfinished games and
wrong-season answers are recorded as such and never read as a player not playing. A
box score that fails the checks (points against the score, minutes against the game's
length, a team without rows, duplicates) is quarantined: outcome `invalid`, its rows
kept apart in `quarantined_lines.jsonl` and never used. Israel's schedule has no status
field, so a game there counts as final only three hours after tip-off (the next day
without a time). Third-party data stays out of Git.

Players are matched to EuroLeague players registered with the club of one of their
games on that game's date: exact names, or surname plus first name (or initial, or a
3+ letter prefix: Will / William) when unique. Ambiguous names are left unresolved;
`seasons/<season>/domestic_crosswalk.yaml` settles them by hand. A match says who a
player is, not which games count: every game is checked again against the
registration in force on its date, so a game before he joined (or at a former club)
is set aside, never made his current club's evidence.

## Signals and adjustments

See the module docstring of `elfantasy.experiments.domestic`. In short: each covered
player gets a participation class from the club's latest domestic game (played, listed
but did not play, not listed; and, for players listed doubtful in the round file,
whether he played domestically within a week), his latest domestic minutes and his
domestic minutes in the 72 hours before the EuroLeague game's official UTC tip-off. The
effects -- how P(plays) moves per class, the role and workload slopes -- are **fitted on
earlier rounds only** and shrunk towards no effect. `experiment.yaml` holds the
provisional windows and shrinkage; none of its values is an effect size.

A player listed out (P(plays) at most 0.02) is never moved. If he played domestically
within the week, that is reported ("listed out but played domestically"), not acted on:
in Rounds 2-14 all six such players stayed out of the EuroLeague box score. Not being in
the club's latest game means nothing for a player who was not registered on its date, or
whom an unresolved domestic name could be.

The **calibration control** asks how much of the gain needs no domestic data: P(plays)
shifted per injury category (doubtful, healthy) and role tier, fitted on earlier rounds
the same way. `calibration+participation` measures the domestic classes on top of it.

## Commands

```bash
elfantasy domestic collect                      # schedules + new box scores (incremental)
elfantasy domestic refresh --days 10            # recheck recent finals for corrections
elfantasy domestic status                       # coverage, outcomes, unresolved players
elfantasy experiment domestic snapshot --round 15
elfantasy experiment domestic project --round 15 --evidence <snapshot>/evidence.json
elfantasy experiment domestic backtest           # Rounds 2+ in order, held-out from Round 10
elfantasy experiment domestic forecast --round 15  # forward test: save the forecasts before tip-off
elfantasy experiment domestic forward            # forward test: score the saved forecasts
```

`project` refuses to run without an explicit evidence snapshot (and one built before
this version: rebuild it). The backtest builds each round's evidence as of that round's
first tip-off and scores the baseline, the domestic variants, the calibration control,
OddsPapi and OddsPapi + domestic on identical rows (Brier score of P(plays) against being
dressed, expected-minutes RMSE, fantasy-points RMSE, rank correlation, top-40), overall,
on the covered clubs and on players with domestic evidence, plus paired differences on
the covered clubs with a 90% interval from a bootstrap over rounds.

## Results so far (1 December rerun, retrospective)

Covered clubs, Brier score of P(plays), mean per round:

| Rounds | baseline | calibration | participation | calibration + participation |
|---|---|---|---|---|
| 2-9 (development) | 0.1771 | 0.1073 | 0.1096 | 0.0965 |
| 10-14 | 0.1837 | 0.0915 | 0.0926 | 0.0836 |

Most of the gain over the baseline needs no domestic data: the baseline gives
deep-bench players listed healthy a 97% chance to be dressed, and they were dressed 46%
of the time. On top of the calibration, domestic participation lowered the Brier score
by 0.0108 (rounds 2-9, 90% interval -0.0143 to -0.0073, better in 8 of 8 rounds) and
0.0080 (rounds 10-14, -0.0117 to -0.0045, 5 of 5). Rounds 10-14 were looked at during
development, so this is not a clean held-out result. Fantasy-points RMSE barely moves
(6.872 to 6.867 in rounds 10-14); the role and workload adjustments gain nothing.

## Forward test

[`forward_spec.yaml`](forward_spec.yaml) freezes the specification from Round 15: the
candidate (calibration + participation) against the reference (calibration), decided
after six informative rounds by a rule fixed in advance. Nothing feeds the planner in
the meantime.

Before each round's first tip-off (and after its round file is written), `forecast` saves
in `<data dir>/.../experiments/domestic-v1/forward/round_NN/<stamp>/` every variant's
P(plays), minutes and expected score, the domestic evidence, the fitted calibration and
class shifts, and a manifest: the time, the deadline, the code commit and whether the
checkout was clean, the SHA-256 of the settings, of the spec, of every input file read and
of the saved files. It refuses to run after the first tip-off, with settings other than
the frozen ones, or (unless `--allow-uncommitted`, which never counts) with uncommitted
code. `forward` scores the latest valid saved forecast of each finished round against its
box scores as saved -- nothing is refitted or reprojected -- skips rounds without one,
and applies the decision rule. A round whose candidate equals the reference (no domestic
signal: the covered clubs play no domestic games between 22 November and 5 December, so
Round 15 has none) is scored but is not one of the six decision rounds.

## Limits

- The historical domestic boxes were downloaded after the rounds they inform: the games
  were played before each cutoff, the downloads were not, and the backtest rebuilds every
  forecast now. Forecasts saved before a deadline exist only from Round 15, the start of
  the forward test.
- Seven of twenty EuroLeague clubs are covered.
- Each league's efficiency is the PIR formula: on 1 December it matched the rebuilt PIR
  on all 746 ACB rows, all 234 Israeli rows and 244 of 247 LKL rows (three off by one).
  It is still kept as a domestic figure, apart from EuroLeague PIR: the opposition and
  roles differ. Domestic performance is not used by this version.
- Israel's minutes are whole numbers: a few seconds on court can read as 0 minutes.
- Minutes adjustments scale the player's own expected score; teammates' minutes are
  not redistributed (P(plays) changes are, through the model's own availability input).
