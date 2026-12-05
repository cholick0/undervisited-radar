# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cholick0/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cholick0/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". The program reads one snapshot of Roblox game records and writes a
ranked list of at most 10 game ids under 25,000 total visits that it expects
to pass 100,000 visits within the following 30 days, likeliest first.

## How it works

`main.ts` (Node 22, standard library only) scores every eligible game with a
small blended forecaster fitted on the kit's 12 practice snapshots:

- **Features** capture the level a game has reached, its log-growth slope and
  how sustained that slope is (slope t-statistic, acceleration), whether its
  recent history is a one-day spike already fading (single-day jumps over 4x
  revert the projected level toward the pre-spike baseline), launch effects
  for games at most 5 days old (mid-level launches with staying power can
  break out; launches above ~1,500 visits a day usually fade), and staying
  power from the favorites share and average session length.
- **Projections** extrapolate the robust current level under the recent
  growth rate for 10 and 30 days, plus a quality-adjusted persistence
  horizon, each compared with the visits still needed to reach 100,000.
- **Blend**: a logistic model of breakout probability averaged on the logit
  scale with a ridge regression of log visits over the next 30 days.
- **Week kind**: the platform drift (median week-over-week change of
  established games) separates viral weeks from quiet ones and from weeks
  where nothing broke out. The list grows while the next pick is expected to
  raise the score; strongly negative drift with only weak candidates returns
  the empty list.

Leave-one-snapshot-out validation on the practice set scores 67 of 69
expected hidden-style points; all 13 public examples pass the kit checker.

## Run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<dir with .in files> MAKEFUN_OUTPUT_DIR=out node main.ts
```

Each `<id>.in` snapshot produces `<id>.out` containing `{"ranked":[...]}`.
The program is deterministic and offline.
