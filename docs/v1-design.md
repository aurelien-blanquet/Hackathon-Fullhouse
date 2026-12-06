# v1: expected-value bot with online opponent modelling

`bots/v1/bot.py` is one self-contained file, as the competition requires. It runs on numpy + eval7, with the equity network weights in `data/`.

## Results (6 Dec 2026)

| Test | v0 | **v1** |
|---|---|---|
| Paired, 300 matches on identical tables vs the opponent population (bb won per match) | +168.7 ± 28.3 | **+282.0 ± 32.3** |
| v1 − v0 on the same tables | | **+113.3 ± 42.3** |
| vs the 5 reference bots, 300 matches (bb/100) | +29.4 ± 2.8 | **+65.7 ± 9.9** |
| Busted (out of 40 matches) | 14 | **11** |
| Decision time (full core): median / max | ~0.1 ms / 1 ms | 9 ms / 22 ms (limit: 2,000 ms) |

The opponent population (`pokerdl/population.py`) is **our own guess** at what other students' bots look like: tight, loose, passive, aggressive, calling stations, maniacs, noisy bots, plus the reference bots and v0. The real field may differ, so these numbers measure progress, not a prediction of the final ranking.

## How a decision is made

1. **Shadow table.** The engine's logs have no street markers, and `match_action_log` records each bot's *raw* action, which the engine silently corrects: "check" while facing a bet becomes a call, and a raise bigger than the stack becomes an all-in. `Shadow` replays the betting exactly like `engine/game.py`, so for every action we know what that player was facing. `tests/test_shadow.py` checks this against the real engine on every decision, including deliberately invalid actions.
2. **Opponent model (`OppModel`).** For every opponent, it counts fold / call / raise in each situation: preflop by number of raises and size to call, postflop by bet size relative to the pot.
   - The counts are shrunk toward a population prior, so v1 is cautious early and sharper as evidence accumulates.
   - Evidence transfers between neighbouring situations in one direction only: "calls small bets" ⇒ "calls big bets too", but not the reverse.
3. **Call multiplier (learning their algorithm).** Most bots continue against a bet iff their equity vs a random hand ≥ *m* × pot odds. v1 fits *m* per opponent by maximum a posteriori over every bet that opponent has faced.
4. **Ranges.** Bots play monotonically: stronger hands make more aggressive actions. So an opponent who bets 30% of the time in a situation holds roughly the top 30% of hands, measured on an **absolute** strength scale. Each action Bayesian-reweights the 1,326 possible hands. A small "bluff" share (`BLUFF_EPS`) keeps every hand possible.
5. **EV engine.** v1 runs a Monte Carlo of 400 samples of opponent hands (drawn from their ranges) and board runouts, and computes the EV of every candidate action. That covers:
   - **fold equity:** who folds, under each opponent model
   - **re-raises:** we then decide to call or fold, on average
   - **implied / reverse-implied odds:** future bets won when we improve, lost when we get outdrawn
   - **pressure:** players still to act may raise our check or call
6. **Robustness and survival.**
   - **Ambiguity aversion:** a raise's EV is computed under both opponent models (pure frequencies vs pot odds), and v1 keeps the **worse** one.
   - **Survival cost:** going broke costs P(bust) × (hands left × our edge per hand).
   - **Overbet cap:** no bet bigger than 2.5× the pot unless stacks are short.

## What the debugging taught us (each step measured with `scripts/compare.py`)

| Step | v1 − v0 (bb per match) | Lesson |
|---|---|---|
| First working version | −87 ± 41 | It shoved weak hands: the preflop model ignored bet size. |
| Absolute-strength thresholds | | A player who checked holds weak hands and folds *more*, not the same %. |
| Lower confidence bound on fold % | −110 ± 50 | Pessimism on folds is *optimistic* for value bets. It backfired, so it's switched off. |
| Call multiplier *m* (pot-odds model) | −133 ± 49 | Calibration (`scripts/calibrate.py`) showed fold rate vs shoves predicted 29%, actual 76%. |
| Survival cost | −98 ± 50 | v1 busted in 25/40 matches but won +500 bb when it survived: **busting was the leak**. |
| Worse-of-two-models EV | +39 ± 55 | One opponent model can't fit every bot, so assume the unfavourable one when extrapolating. |
| Overbet cap 2.5× pot | **+113 ± 42** | Giant overbets are where the models have no data. |

## Knobs (top of `bot.py`)
`N_SAMPLES`, `PRIOR_K`, `BLUFF_EPS`, `FUTURE_BET_FRAC`, `OOP_REALISATION`, `CALL_MULT_PRIOR`, `SURVIVAL_BB_PER_HAND`, `OVERBET_CAP`, `SHORT_STACK_BB`.
Change one, then measure it with `scripts/compare.py bots/v1/bot.py bots/v0/bot.py --matches 300`.

## Known weaknesses: where the next gains are
- **The opponent model is hand-made**: frequency tables, two fixed structural models and a fixed bluff share. → Replace it with a **neural opponent model** (next step, deep learning): a network that reads an opponent's action history and predicts P(fold / call / raise | situation, hand strength), trained on millions of simulated decisions from a varied bot population.
- **One-street lookahead.** Future streets only enter through the implied-odds term and the realisation factor.
- **Preflop is weak in theory.** v1 often limps strong hands, because raising's future value (initiative) isn't modelled.
- **Tools:** `scripts/diagnose.py` (style stats, chips by line), `scripts/trace_hand.py` (v1's reasoning in its worst hands), `scripts/calibrate.py` (predicted vs actual).
