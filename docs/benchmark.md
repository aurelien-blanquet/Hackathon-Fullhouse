# Benchmark

How we decide whether a change to the bot is an improvement.

```bash
python tools/fetch_opponents.py                          # once: downloads the public bots into external/
python scripts/compare.py NEW/bot.py OLD/bot.py --matches 100            # mixed tables (default)
python scripts/compare.py NEW/bot.py OLD/bot.py --pool final              # strong tables only
```

## Long runs on a laptop (`scripts/long_bench.py`)

80 matches only resolve ±75 bb/match, because a match is winner-take-all in practice: stacks
carry over and it ends when one bot holds every chip, so a bot scores about −100 (busted) or
+500 (won the table) and the paired difference is about −600, 0 or +600 (sd ≈ 340). Resolving
±25 bb/match needs ~700 pairs per pool; ±10 needs ~4,500.

```bash
python scripts/long_bench.py bots/v2/bot.py bots/v1/bot.py --hours 8        # overnight, ~12k pairs
python scripts/long_bench.py bots/v2/bot.py bots/v1/bot.py --target 25      # stop at ±25 in every pool
python scripts/long_bench.py --report results/v2_vs_v1.jsonl                 # check a running file
```

Same paired matches as `compare.py` (pair k of a pool is identical to compare.py's match k with
the same `--seed0`; checked), plus: every pair is appended to `results/<A>_vs_<B>.jsonl` at once,
so Ctrl-C and re-running the same command resumes; pools (default final, qualifier, unseen) are
interleaved so a time budget stays balanced; a running report every `--every` pairs; on macOS it
runs under `caffeinate` so the Mac does not sleep. The report adds table wins / busts per bot and
a sign test on the non-tied pairs. Default workers = cores − 2 (8 on a 10-core M-series Mac,
~2.3 s per pair).

## Paired matches

Match *k* is played twice, once with A and once with B in the same seat, with the same
cards, the same opponents and the same opponent randomness. Most of the luck cancels in
the difference A − B. The report gives bb won per 400-hand match with a 95% interval.

**Reproducibility is tested** (`tests/test_benchmark.py`): a bot against an identical copy
of itself must score exactly 0, and two runs of the benchmark give identical per-match
results (`--out`). Getting there required:
- seeding every random source before each run: Python's `random`, `np.random`, and
  **eval7's own C-level Monte Carlo RNG** (`eval7.xorshift_rand.seed`);
- a fixed `PYTHONHASHSEED` (compare.py re-launches itself with it): some bots iterate
  over sets of strings, whose order otherwise changes from process to process;
- removing wall-clock deadlines from two opponents' (iteration-capped) Monte Carlo loops,
  which only cut in on a loaded machine (`PATCHES` in tools/fetch_opponents.py).

Before this, v2 vs an identical v2 scored +26.6 ± 47 bb/match: noise hiding real effects.

## Luck adjustment

`pokerdl/luck.py` (a simple relative of AIVAT, the variance reduction used by the
GTO Wizard Benchmark, arXiv:2603.23660). When everyone left in the hand is all-in,
we credit each player with their *expected* share of the pot over all runouts
(exact on the flop and turn, 600 Monte Carlo runouts preflop) instead of the
cards that actually came. Unbiased, since the correction has expectation 0. It only
removes runout luck, so the gain is modest (about −5% interval width). The main
remaining noise is divergence: once A and B act differently, the rest of the match
plays out differently.

## Opponent pool (`pokerdl/pool.py`)

| tier | bots |
|---|---|
| **elite**: real FullHouse 2026 entries | londrwus (1st/~500 qualifiers, 26th final), gunslinger (4th final), tw_dutch (14th Q2), advit_dcfr (Deep CFR, 12th/500+), zealous (top 40), txnujk_final (top 64), gonfdcg_rmc5 |
| **strong**: practice bots from those repos + ours | advit_bayes, advit_hydra, advit_cfr28, advit_solver, tw_adaptive, tw_rangemc, tw_modeler, v1 |
| **population**: our synthetic field | archetypes (nit, tag, lag, station, maniac, noisy), reference bots, v0 |

Table kinds: **final** = 5 strong opponents (2/3 elite), **qualifier** = 2 strong + 3
population, **mixed** (default) alternates them, **population** = the old benchmark.

The external bots are MIT-licensed public repos, pinned to reviewed commits
(no network, subprocess, exec, pickle or file writes) and never committed here.
One benchmark-only patch seeds an unseeded RNG in `advit_cfr28` (see `PATCHES`).
`load_bot` gives each bot its own import path and fresh module state, since several
authors ship modules with the same names (`bot/`, `bot.py`, `src/`).

## Results log

| date | A vs B | pool | difference (bb/match, 95%) |
|---|---|---|---|
| 2026-12-08 | v2 + commitment fold equity (COMMIT_K=2.5) vs v2 | mixed, 100 | −47.6 ± 52.9 → kept off |
| 2026-12-08 | v2 + push/fold ≤12bb vs v2 + commitment | mixed, 100 | +0.1 ± 0.2 (almost never triggers) |
| 2026-12-08 | **v2 vs v1** | mixed, 100 | **−122.9 ± 70.1** (strong tables −133 ± 84, qualifier −113 ± 113) |

| 2026-12-09 | v2 without NN range updates vs v2 | mixed, 80 | **+82.6 ± 70.0** (range updates were the damage) |
| 2026-12-09 | v2 without NN preflop "who continues" vs v2 | mixed, 80 | −7.3 ± 68.2 |
| 2026-12-09 | v2 without NN fold / re-raise predictions vs v2 | mixed, 80 | −29.7 ± 67.5 |
| 2026-12-09 | **v2 + network retrained on real bots vs v1** | mixed, 80 | **+19.1 ± 79.6** (was −122.9) |
| 2026-12-09 | same | heldout, 60 | −31.2 ± 100.5 |
| 2026-12-09 | new v2 without NN range updates vs new v2 | mixed, 80 | −18.1 ± 88.3 (no longer harmful) |
| 2026-12-09 | v2 + trust, network blind to 2 authors, vs v1 | unseen, 80 | +11.8 ± 75.9 |
| 2026-12-09 | same, trust on vs off | unseen, 80 | −15.1 ± 71.5 |
| 2026-12-09 | v2 + preflop fix (no busting cost on non-all-in re-raises) vs v2 | mixed, 80 | +23.2 ± 74.1 (all-strong tables +109.8 ± 104.4); kept: provable bug |
| 2026-12-09 | v2 + next-street lookahead on flop/turn calls vs v2 + preflop fix | mixed, 80 | −32.7 ± 71.0 → off (calls turned into raises) |
| 2026-12-13 | **v2 vs v1** (`long_bench.py`, 7.8 h on the Mac) | final / qualifier / unseen, 6,000 each | **−1.5 ± 5.2**: final +4.6 ± 9.2, qualifier −3.0 ± 9.0, unseen −6.1 ± 9.0; pairs won 4,139 vs 4,392 (sign p = 0.006), tables won 7,946 vs 8,234, busts 8,336 vs 8,364 |

### Calibration on strong tables (`scripts/calibrate.py --pool mixed`, 60 matches)

v2 **under**-estimates folds (first-in raises 58% predicted vs 75% actual; postflop bets 22–60%
vs 44–74%) and its bet EVs match outcomes: its steals and frequent flop bets are profitable
here, even though the top bots bet less. Calls are the weak spot: one-street EVs overrate
flop/turn calls in big pots (flop +12.8 predicted vs −2.3 ± 12.6 actual; turn +37.1 vs
+15.5 ± 18.8), while river calls, with no betting left, match (+81.7 vs +85.2).

v2 beat v1 on the old synthetic population but lost to it against real entries: the
opponent network, trained only on synthetic bots, scored a loss of 0.607 on real bots'
actions (0.330 on synthetic ones), so its Bayesian range updates were confidently wrong.
Retrained on population + real-bot data (`gen_opp_data.py --real train`), it scores 0.423
on real bots and 0.430 on 4 bots it never saw (`scripts/eval_oppnet.py`), and v2 is back
level with v1. Note that the mixed pool contains the bots the network trained on: the
`heldout` pool is the out-of-sample check.

### Generalization to unknown bots (9 Dec)

72 public bots from 6 authors (`tools/fetch_opponents.py`), labeled per decision
(`gen_opp_data.py --real all`). Bots by the same author share code, so "unseen" = a whole
author held out.

Leave-one-author-out (`scripts/loao.py`, loss on that author's bots in separate matches):

| author held out | trained with author | author never seen | gap |
|---|---|---|---|
| londrwus (14 bots) | 0.473 | 0.485 | +0.012 |
| zealous (1) | 0.433 | 0.447 | +0.014 |
| gonfdcg (7) | 0.461 | 0.495 | +0.034 |
| tumbleweed (35) | 0.315 | 0.351 | +0.036 |
| advit (12) | 0.471 | 0.515 | +0.045 |
| txnujk (3) | 0.489 | 0.547 | +0.058 |
| ours (v1, v2) | 0.517 | 0.591 | +0.075 |
| **mean** | | | **+0.039** |

The old network (synthetic bots only) scored 0.604 on londrwus + gonfdcg bots; one trained
on the other 4 authors scores 0.484: **diversity of training bots is what generalizes**.

Chips on tables made only of the 21 londrwus + gonfdcg bots (`--pool unseen`), with a network
that never saw either author:

| A vs B | difference (bb/match, 80 matches) |
|---|---|
| v2 (trust) vs v1 | +11.8 ± 75.9 (v2 +260, v1 +249 bb/match vs these unknown bots) |
| v2 trust on vs off | −15.1 ± 71.5 |

Both bots win big against unknown strong bots; v2 and v1 are level, and per-opponent trust
has no measurable effect (kept on as a safeguard). Effects of this size are below what
80 matches can resolve (±75 bb/match): more matches = more CPU.

Checked 10 Dec (`calibrate.py --out`, 80 matches, 209 big-pot flop/turn calls): the calls a
corrected model would fold are break-even (predicted −9.6..+3.3 bb: actual −1.8 ± 8.0; +3.3..+16.4:
+0.2 ± 12.2), so folding them would gain at most ~+2 bb/match. The overestimate is in the clearly
profitable calls (predicted > +16 bb: actual +32.5 ± 26.1 each), where it changes no decision.
Multi-street EV for calls: not worth building.

### v2 vs the best public bots, in the same seat (13 Dec, `compare.py`, mixed tables, 80 matches)

| A vs B | A | B | difference (bb/match) |
|---|---|---|---|
| v2 vs londrwus (1st/~500 in 2026 qualifiers) | +229.6 | +81.1 | **+148.5 ± 77.4** (all-strong tables +219.9 ± 111.0) |
| v2 vs gunslinger (4th in the 2026 final) | +229.6 | +89.5 | **+140.0 ± 85.5** (all-strong tables +194.0 ± 116.2) |

In this field v2 is clearly stronger than the best public 2026 bots playing its seat. The
field is those bots themselves, so this says nothing about the (unknown, probably stronger)
2027 field.

`scripts/spot_gap.py` (decision-level comparison: fork at each HERO decision where a reference
bot would act differently, play the rest of the hand out both ways on the same deals) agrees:
in a first match, copying londrwus's choices would have lost chips in most spot types (47%
agreement). With no public bot better than v2, it is most useful with v2's own alternative
actions as the "reference".
