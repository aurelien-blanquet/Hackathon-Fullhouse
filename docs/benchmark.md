# Benchmark

How we decide whether a change to the bot is an improvement.

```bash
python tools/fetch_opponents.py                          # once: downloads the public bots into external/
python scripts/compare.py NEW/bot.py OLD/bot.py --matches 100            # mixed tables (default)
python scripts/compare.py NEW/bot.py OLD/bot.py --pool final              # strong tables only
```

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

v2 beat v1 on the old synthetic population but lost to it against real entries: the
opponent network, trained only on synthetic bots, scored a loss of 0.607 on real bots'
actions (0.330 on synthetic ones), so its Bayesian range updates were confidently wrong.
Retrained on population + real-bot data (`gen_opp_data.py --real train`), it scores 0.423
on real bots and 0.430 on 4 bots it never saw (`scripts/eval_oppnet.py`), and v2 is back
level with v1. Note that the mixed pool contains the bots the network trained on: the
`heldout` pool is the out-of-sample check.
