# poker-dl — deep learning poker bot for FullHouse Hackathon 2027

Six-max No-Limit Hold'em bot for the [FullHouse Hackathon](https://fullhousehackathon.com)
(London, Q1 2027). The goal is to learn deep learning, from supervised learning up to
reinforcement learning, while building something that can compete.

**New here? Start with [`training/`](training/README.md):** a 5–6 h crash course in poker maths, PyTorch and RL for poker, with exercises.
Plan to January: [`ROADMAP.md`](ROADMAP.md).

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
scripts/
  gen_equity_data.py   generate (spot -> equity) training data
  train_equity.py      train equity MLP in PyTorch, export to numpy .npz
  evaluate.py          benchmark a bot at 6-max tables (bb/100 with 95% CI)
bot/               the submission: bot.py + data/equity_net.npz
training/          crash-course guide + exercises (TODO versions) + solutions/
tools/             precheck.py (validator rules), make_exercises.py (regenerates the TODO files)
```

## Quick start
Install: see **Setup** in [`training/README.md`](training/README.md#setup-once) (macOS / Linux / Windows). Then:
```bash
python scripts/gen_equity_data.py --n 5000 --rollouts 5000 --out data/equity_val.npz --seed 999
python scripts/gen_equity_data.py --n 1500000 --rollouts 100 --out data/equity_train.npz
python scripts/train_equity.py --epochs 8 --out bot/data/equity_net.npz
python scripts/evaluate.py bot/bot.py --matches 200
```
Before submitting, run the official validator from the engine repo against the bot:
`python sandbox/validator.py path/to/bot.zip`.
