# v2: the neural opponent model (deep learning part)

**Question the network answers:** *given everything this bot has done so far in the match,
what will it do now: fold, check/call, or bet/raise, if it holds this hand?*

v1 answered this with hand-made frequency tables and a fitted "call multiplier". v2 learns it.

## The architecture

```
 opponent's past actions in this match            each one = situation it faced (15 numbers)
 (from match_action_log, never its cards)                   + what it did (one-hot, 3)
        │
        ▼   φ  (small MLP, applied to every past action separately)
   [64]  [64]  [64]  ...  [64]
        │
        ▼   MEAN over the real actions (ignore padding) + log(count)
   z = "style fingerprint" (65 numbers)
        │
        ▼
 [ current situation (15) , hand strength E, E − pot odds , z ] ──► head MLP ──► logits
                                                                                 fold · passive · aggressive
```

- **Why mean-pooling (DeepSets)?** The order of past actions barely matters for reading a style, and it handles any number of them, including zero for an opponent we've never seen. It's also simple to run in numpy. A recurrent network or attention is a good experiment (see below).
- **Why does the network take the opponent's hand strength `E` when we never see their cards?**
  - In **training** we run the simulator, so we know every bot's cards: the labels are exact.
  - In **play** we evaluate the network for **all 1,326 possible hands** and use P(action | hand) as a Bayesian likelihood. Their actual action reweights their range: `weights *= P(action | hand)`.
  - The same network predicts, for each hand sampled in the Monte Carlo, whether they'd fold to our bet.
- **Why a masked loss?** Folding is impossible (and pointless) when there's no bet to face, so that logit is masked out.
- **Why "history dropout" in training?** Most training rows come from late in matches, where the history is long. Half the time we pretend the model has seen only a random fraction of the history, so it also works in the first hands of a match.

## Results (7 Dec 2026)

Dataset: 500 simulated matches = **667,595 decisions** from a *wider* population than the test field: random rule-bot parameters, reference bots, v0. Validation uses 60 different matches.

| | Validation loss (cross-entropy) |
|---|---|
| Always predict the average action frequencies | 0.675 |
| Network, after 40 epochs (3 min on CPU) | **0.326** |

**In-context learning**: same validation decisions, letting the network see only the opponent's last *k* actions:

| *k* past actions | 0 | 5 | 20 | 50 | 96 |
|---|---|---|---|---|---|
| loss | 0.573 | 0.396 | 0.303 | 0.278 | **0.270** |

After ~20 actions (a few hands) the network has largely "read" a bot it has never seen, with no gradient step during the match. That's the "learn their algorithm in fewer than 400 hands" idea, done by a neural network.

### In the bot: chips (paired matches on identical tables vs the test population)

| Variant | vs v1 (big blinds per 400-hand match) |
|---|---|
| v2 robust (`NN_ROBUST = True`: bets use the worst EV of network / v1's two models), 1st batch of 200 | +29.8 ± 48.9 |
| same, 2nd batch of 200 (new seeds) | +114.5 ± 47.9 |
| **v2 robust, pooled 400 matches** | **≈ +72 ± 34** |
| network only for bets (`NN_ROBUST = False`), 200 matches | −3.9 ± 48.6 |

So the network helps most as an **extra, sharper opinion**: it updates ranges and votes on every bet, but v1's simple models still veto when it is the only one optimistic. Decision time rises to a median of 17 ms (worst ~45 ms on a full core), still far under the 2 s limit.

Note how noisy single batches are: +30 then +114 for the same bot. That's why we never trust fewer than a few hundred paired matches.

## Your part: 5 functions in `pokerdl/oppnet_model.py` (~1/3 of the code)

The full solution is in `pokerdl/solutions/oppnet_model.py`: try on your own first! Each TODO has a docstring saying exactly what to return.

| # | Function | New concept |
|---|---|---|
| 1 | `OpponentNet.encode_history(events, mask)` | set encoder: φ on every action, **masked** mean-pool, count feature |
| 2 | `OpponentNet.predict(sit, E, z)` | conditioning a prediction on a learned embedding |
| 3 | `masked_cross_entropy(logits, target, facing)` | masking impossible actions in a loss |
| 4 | `np_encode_history(w, events)` | porting the encoder to numpy (no PyTorch in the sandbox) |
| 5 | `np_action_probs(w, sit, E, z)` | numpy head + masked softmax |

Workflow:
```bash
git pull
python -m pytest tests/test_oppnet_model.py -v           # skipped = still TODO, failed = wrong, passed = right

# once all pass: data (~15 min, not in git), training with YOUR code (~4 min), evaluation
python scripts/gen_opp_data.py --matches 60  --out data/opp_val.npz --seed0 900000
python scripts/gen_opp_data.py --matches 500 --out data/opp_train.npz
python scripts/train_oppnet.py --epochs 40               # writes bots/v2/data/oppnet.npz
python scripts/compare.py bots/v2/bot.py bots/v1/bot.py --matches 200
```
`train_oppnet.py` uses your `pokerdl/oppnet_model.py` by default (`--impl solution` for mine).

## Experiments worth trying (each one is a real DL lesson)
1. **Without history dropout** (set `truncate_prob=0` in `train_oppnet.py`): watch the *k* = 0 and *k* = 5 losses get worse, which is the early-match problem.
2. **More data vs a bigger network:** 1,000 matches vs `hidden=256`. Which one helps more?
3. **Attention pooling** instead of a plain mean: weight each past action by a learned score (softmax). Does it beat DeepSets?
4. **A GRU over the history** (order-aware): can it spot bots that change style mid-match?
5. **Calibration:** bucket predictions by P(fold) and compare with the actual fold rate, as `scripts/calibrate.py` does for the whole bot.
