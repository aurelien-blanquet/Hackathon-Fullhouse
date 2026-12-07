# poker-dl — deep learning poker bot for FullHouse Hackathon 2027

Six-max No-Limit Hold'em bot for the [FullHouse Hackathon](https://fullhousehackathon.com)
(London, Q1 2027). The goal is to learn deep learning, from supervised learning up to
reinforcement learning, while building something that can compete.

**New here? Start with [`training/`](training/README.md):** a 5–6 h crash course in poker maths, PyTorch and RL for poker, with exercises.
Plan to January: [`ROADMAP.md`](ROADMAP.md).

## Current bot: v1 (expected-value bot that learns its opponents during the match)
| | v0 | **v1** |
|---|---|---|
| vs opponent population, same tables (bb won per 400-hand match) | +169 ± 28 | **+282 ± 32** |
| vs the 5 reference bots (bb/100) | +29 ± 3 | **+66 ± 10** |

v2 (v1 + neural opponent model) beats v1 by **≈ +72 ± 34 bb per match** (400 paired matches): it is the new best bot, `dist/bot_v2.zip`.

How it works and what we learned building it: [`docs/v1-design.md`](docs/v1-design.md).

**v2 = v1 + a neural opponent model** that reads each opponent's past actions and
predicts what they'll do with any hand ([`docs/v2-neural-opponent-model.md`](docs/v2-neural-opponent-model.md)).
**Your TODOs are in `pokerdl/oppnet_model.py`**, with checks in `tests/test_oppnet_model.py`.

## Competition constraints (2026 rules from the official engine repo; the 2027 rules may differ)
- You submit `decide(state) -> action`, called once per action. The limit is **2 s per action, 0.5 CPU core and 768 MB RAM**.
- Available libraries: **numpy, scipy, scikit-learn, eval7, treys**. There is **no PyTorch**, so we train in PyTorch and run inference in numpy.
- You can submit `bot.zip`, containing `bot.py` and a `data/` folder of up to 200 MB with weights. Files can only be read at import time.
- No pickle, threading, subprocess or network.
- Matches are 400 hands at 6-max tables, starting with 10,000 chips at 50/100 blinds. Stacks carry over between hands.
- Ranking is by cumulative chip delta in a Swiss tournament. The top 64 go through to the finals.
- Bots never see opponents' cards. They only see actions, through `action_log` and the last 200 entries of `match_action_log`.

## Layout
```
vendor/            official engine (MIT) + reference bots, copied from the 2026 engine
                   (github.com/mbatv/fullhouse-engine, identical to uzlez/fullhouse-engine)
pokerdl/sim.py     fast in-process match simulator (~10k hands/s), same semantics as sandbox/match.py
pokerdl/cards.py   card encoding + Monte Carlo equity (eval7)
pokerdl/population.py  opponent population for testing (nit, TAG, LAG, station, maniac, noisy + reference bots + v0)
scripts/
  gen_equity_data.py   generate (spot -> equity) training data
  train_equity.py      train equity MLP in PyTorch, export to numpy .npz
  evaluate.py          benchmark a bot vs the 5 reference bots (bb/100 with 95% CI)
  compare.py           paired comparison of two bots on identical tables (the main yardstick)
  diagnose.py          playing-style stats + chips won/lost by line
  trace_hand.py        print v1's reasoning (EVs, ranges) in its worst hands
  calibrate.py         v1's predicted fold rates / EV vs what actually happened
bots/v0/           baseline: equity net + pot-odds rules
bots/v1/           EV bot with online opponent modelling (bot.py + data/)
bots/v2/           CURRENT BEST: v1 + neural opponent model (data/oppnet.npz)
pokerdl/oppdata.py, scripts/gen_opp_data.py   dataset: every decision of simulated bots (with their true hands)
pokerdl/oppnet_model.py   YOUR opponent network (TODOs); solution in pokerdl/solutions/
scripts/train_oppnet.py   train it, measure in-context learning, export to numpy
docs/              design notes
tests/             shadow table vs the real engine; checks for your opponent network (python -m pytest tests)
training/          crash-course guide + exercises (TODO versions) + solutions/
tools/             precheck.py (validator rules), make_exercises.py (regenerates the TODO files)
```

## Quick start
Install: see **Setup** in [`training/README.md`](training/README.md#setup-once) (macOS / Linux / Windows). Then:
```bash
python scripts/gen_equity_data.py --n 5000 --rollouts 5000 --out data/equity_val.npz --seed 999
python scripts/gen_equity_data.py --n 1500000 --rollouts 100 --out data/equity_train.npz
python scripts/train_equity.py --epochs 8 --out bots/v0/data/equity_net.npz
python scripts/compare.py bots/v1/bot.py bots/v0/bot.py --matches 300   # is my change better?
python scripts/evaluate.py bots/v1/bot.py --matches 200                 # vs the reference bots
```
Submit: zip the **contents** of `bots/v2/` (`bot.py` at the root of the zip, plus `data/`).
Before submitting, run the official validator from the engine repo against the zip:
`python sandbox/validator.py path/to/bot.zip`.
