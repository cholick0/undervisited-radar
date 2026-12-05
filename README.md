# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cholick0/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/cholick0/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" ($500). Given one snapshot of game records, the program writes a
ranked list of at most ten games below 25,000 total visits that it expects
to pass 100,000 visits within the next thirty days, likeliest first — and
writes an empty list for a week where nothing looks ready to break out.

## Approach

`main.ts` runs on Node 22 using only the standard library. It is a small
blended forecaster fitted on the kit's twelve practice snapshots
(2,325 eligible games, 68 breakouts):

1. **Evidence per game.** A robust current level (a blend of the last
   three days' mean and the last five days' median), a shrunk log-growth
   slope with its t-statistic and acceleration, and a spike detector: a
   single-day jump beyond 4x in the last week marks a fading spike, so
   projections revert toward the pre-spike baseline. Games up to five
   days old get launch features — a band around 1,000 visits a day, a
   hinge above 1,500, day-one level, retention and floor — and staying
   power is read from the favorites share and average session length.
2. **Projections.** The level is extrapolated under the effective growth
   rate for 10 and 30 days, flat, and under a persistence horizon that
   stretches with quality and platform drift. Each projection is scored
   as the log ratio of expected visits to the visits still needed.
3. **Blend.** A logistic model of breakout probability is averaged on the
   logit scale with a ridge regression of log visits over the next thirty
   days, itself mapped through a logistic on log(predicted / needed).
   The 35-feature weights are embedded in `main.ts`.
4. **Week kind.** The platform drift — the median week-over-week log
   change of established games — separates viral weeks (fill all ten
   slots, lower probability floor) from quiet ones, and a strongly
   negative drift with only weak candidates returns the empty list. The
   list otherwise grows greedily while the next pick is expected to
   raise the discounted score.

Validation: leave-one-snapshot-out cross-validation on the practice set
scores 67 of 69 expected hidden-style points, and all 13 public examples
pass the kit checker (ex1 1.0000; p01–p09 0.5531–0.9364; p10–p12 1.0000
with empty lists). Two runs produce byte-identical output, and one case
takes roughly 0.19 s including Node startup against a 2 s cap.

## Run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<directory with .in files> MAKEFUN_OUTPUT_DIR=out node main.ts
```

Each `<id>.in` snapshot produces `<id>.out` holding `{"ranked":[...]}`.
In the grader the mounts are `/input` and `/output`. The program is
deterministic, offline, and answers malformed input with an empty list
rather than crashing.
