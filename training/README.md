# Training: what you need to know before building the bot

A quick crash course of about **5–6 hours**: about 1 h of reading, then 3 hands-on exercises.
Read each section, then do its exercise. Each exercise is a Python file with `TODO`s and built-in checks.
Full solutions are in `training/solutions/`, so try the exercise yourself first.

| Step | Read | Do | Time | Status |
|---|---|---|---|---|
| 1 | §1–3 Poker for bot builders | `python training/ex1_poker_math.py` | 1 h 15 | ✅ Done (30 Nov): 12/13 on first try; fixed `ev_bet` (subtract the bet when called) and `ci95` (n−1, ÷√n, 1.96) |
| 2 | §4 PyTorch essentials | `python training/ex2_pytorch_basics.py` | 1 h 45 | ✅ Done (6 Dec) |
| 3 | §5 Reinforcement learning for poker | `python training/ex3_reinforce_pushfold.py` | 1 h 45 | ✅ Done (6 Dec) |
| 4 | §6 How this repo works | run `scripts/evaluate.py` on `bots/v0/bot.py`, then read `bots/v0/bot.py` | 30 min | ⬜ |

### Setup (once)

**macOS / Linux**
```bash
# first time only:
git clone https://github.com/aurelien-blanquet/Hackathon-Fullhouse.git
cd Hackathon-Fullhouse
git pull                                   # every time: get the latest version
python3 -m venv .venv                      # use the python you have (any version >= 3.12)
source .venv/bin/activate                  # your prompt now starts with (.venv)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python training/ex1_poker_math.py          # check: should print "3/13 passed"
```

**Windows (PowerShell)**
```powershell
# first time only:
git clone https://github.com/aurelien-blanquet/Hackathon-Fullhouse.git
cd Hackathon-Fullhouse
git pull                                     # every time: get the latest version
py -m venv .venv
.venv\Scripts\Activate.ps1                 # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python training\ex1_poker_math.py
```

Troubleshooting: always use `python -m pip` rather than bare `pip`, which may not be on your PATH.
`No module named pip` → `python3 -m ensurepip --upgrade`. On Ubuntu/Debian, if `venv` fails → `sudo apt install python3-venv`.
Coming back later? `cd Hackathon-Fullhouse`, `git pull`, re-run the `activate` line, and if `requirements.txt` changed, the `pip install -r` line.

---

## 1. The game, exactly as the engine plays it

- **No-Limit Texas Hold'em, 6 players per table** (6-max). Blinds are **50 / 100** and everyone starts with **10,000 chips = 100 big blinds (bb)**.
  A match is **400 hands**, and **stacks carry over** between hands, so you can bust.
  Ranking is by **total chips won** over the qualifier matches.
- **Hand structure:** blinds → 2 private cards → *preflop* betting → 3 shared cards (*flop*) → betting →
  1 card (*turn*) → betting → 1 card (*river*) → betting → showdown (best 5 of your 7 cards wins).
- **Positions** rotate every hand. On the dealer **Button (BTN)** you act **last** after the flop, which is a big advantage.
  Clockwise from the button: SB (small blind), BB (big blind), UTG, HJ, CO, then BTN.
  The engine doesn't give you the dealer seat directly; `bot.py` works it out from who posted the small blind.
- **What your bot can return:**
  `{"action": "fold" | "check" | "call" | "all_in"}` or `{"action": "raise", "amount": X}`.
  **X is the total bet for this street, not the raise increment.** For example, facing a bet of 300, `raise 900` means "make it 900".
- **What your bot sees:** its own cards, the board, the pot, stacks, the amount to call, `min_raise_to`, this hand's `action_log`,
  and `match_action_log` (the last 200 actions across hands). That last one is the only source for modelling opponents.
- **What it never sees:** opponents' cards, **even at showdown**. You can't learn what villains *had*, only how they *acted*.
- **Limits:** 2 s per action, 0.5 CPU, 768 MB RAM, no threads, no pickle, no network, **no PyTorch**.

Hand rankings, from best to worst: straight flush > four of a kind > full house > flush > straight > three of a kind > two pair > pair > high card.
`eval7.evaluate(cards)` gives a number where higher is better, so you never need to code this yourself.

## 2. The numbers a poker bot thinks in

All amounts are in chips; `pot` already includes the bet you face.

| Concept | Formula | Example | Why the bot needs it |
|---|---|---|---|
| **Equity** | P(win) + ½·P(split) at showdown | AA vs 1 random hand ≈ 85%; vs 5 ≈ 49% | Core input to every decision. The equity net estimates it in microseconds. |
| **Pot odds** | `call / (pot + call)` | pot 300, call 100 → you need **25%** | Call if equity > pot odds (roughly). |
| **EV of a call** | `eq·pot − (1−eq)·call` | 30% eq, pot 300, call 100 → **+20** | The real criterion. It's exactly 0 at pot odds. |
| **EV of a bet** | `f·pot + (1−f)·(eq·(pot+2b) − b)` | pot 200, bet 100, f = 50%, eq = 40% → **+130** | f = fold probability. **Fold equity** is why aggression pays. |
| **Bluff break-even** | `b / (pot + b)` | pot-sized bluff must work **50%** of the time | |
| **MDF** | `pot / (pot + b)` | facing half pot → defend **67%** of your range | The flip side: how often *you* must continue so that bluffs don't auto-profit. |
| **SPR** | `stack / pot` | SPR < 3: top pair is happy to go all-in | Tells you how committed you are. |
| **bb/100** | `chips / 100 / hands × 100` | +4,000 over 400 hands = **+10 bb/100** | The standard win-rate unit. `evaluate.py` reports it. |

**Ranges.** Players don't hold *a hand*; from your point of view they hold a *range* (a distribution over hands).
Each action narrows it. A tight player who re-raises has a much stronger range than a random hand.
Bot v0's equity is computed **vs random hands**, which is why it applies a discount when tight players raise.
Range-aware equity (equity vs the *estimated* range) is a stretch goal in the roadmap.

**Measuring is half the game.** Poker results are extremely noisy. One 400-hand match has a standard deviation of roughly **25–35 bb/100**.
To detect a true edge of 5 bb/100 at 2 standard errors you need `(2·30/5)² ≈ 150` matches.
**Never trust a change you haven't checked with `evaluate.py` over hundreds of matches.**

## 3. Strategy, in one page

- **Game theory optimal (GTO)** play is a Nash equilibrium: it can't be exploited, but it doesn't exploit anyone either.
  Pluribus (2019) beat professionals at 6-max this way: self-play counterfactual regret minimisation (CFR) plus real-time search, on serious compute.
- **Exploitative** play means deviating to punish opponents' leaks: value-bet calling stations relentlessly, fold to tight players' raises, and call wide against maniacs.
  In a student field full of heuristic bots, **exploitation earns most of the chips**. The organisers say Season 2 rewards *adaptation*.
- **Practical recipe for a strong bot:** solid default strategy, plus opponent statistics, plus adjustments.
  The statistics that matter:
  - **VPIP:** how often a player voluntarily puts chips in preflop.
  - **Aggression frequency:** the share of a player's actions that are bets or raises.
  - **Fold-to-raise:** how often a player folds when raised.
- **Position matters.** Play tighter early (more players left to act behind you) and looser on the button.
- **Sizing:** value-bet bigger against players who call too much and smaller against tight ones. All-in when SPR is low and you're ahead.

## 4. PyTorch essentials (everything the project uses)

```python
import torch, torch.nn as nn

x = torch.tensor([1.0, 2.0], requires_grad=True)    # tensor = numpy array + autograd + GPU
y = (x ** 2).sum(); y.backward(); x.grad             # autograd: dy/dx = 2x -> tensor([2., 4.])

class Net(nn.Module):                                 # a model is a Module with layers + forward()
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(113, 256), nn.ReLU(), nn.Linear(256, 1))
    def forward(self, x):
        return self.net(x).squeeze(-1)                # return LOGITS; apply sigmoid/softmax outside

model, loss_fn = Net(), nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for xb, yb in batches:                                # THE training loop: 4 lines, memorise them
    opt.zero_grad()                                   # 1. clear old gradients
    loss = loss_fn(model(xb), yb)                     # 2. forward + loss
    loss.backward()                                   # 3. backprop
    opt.step()                                        # 4. update weights

model.eval()                                          # evaluation: eval mode + no gradient tracking
with torch.no_grad():
    p = torch.sigmoid(model(X_val))
```

Concepts you'll meet, and where they show up in this repo:
- **Loss choice.** The equity target is a probability, so use `BCEWithLogitsLoss` with *soft labels* (targets in [0, 1]); MSE also works.
  For policies (choosing among actions) it's cross-entropy / log-probabilities.
- **Train/validation split.** If train error ≪ validation error, you're overfitting.
  In exercise 2 you'll see train MAE 0.002 vs validation MAE 0.014. The labels themselves have about 0.012 of Monte Carlo noise, so **validation error can't beat the noise of the labels**.
- **Noisy labels are fine for training.** The network learns the *average* label for each input.
  So 1.5M cheap labels (100 rollouts each) beat 15k exact ones. That's the design of `scripts/gen_equity_data.py`.
- **Data augmentation.** Relabelling suits (spades↔hearts, …) doesn't change equity, so `suit_permute` in `train_equity.py` gives up to 24× more data for free.
- **Averages hide edge cases.** The equity net has 0.9 pt mean error but is 55 pts wrong on "quads on the board". Always look at the **worst** errors, not only the mean.
- **Deployment.** The sandbox has no PyTorch, so export the weights (`W` transposed to shape (in, out)) to `.npz` and rewrite `forward` in numpy (≈ 10 lines).
  Always check numpy/torch parity (target < 1e-5).

## 5. Reinforcement learning for poker

Supervised learning needs correct answers. In poker nobody gives you the right action, only a **reward** (chips won) after the fact. RL learns from that.

- **Framing as an RL problem (an MDP):**
  - *state* = what the bot sees, encoded as a vector (equity, pot odds, position, SPR, opponent stats, …)
  - *action* = a small discrete set: fold, check/call, raise ½ pot, raise 1 pot, raise 2 pot, all-in
  - *reward* = chips won or lost in the hand, in big blinds
- **Policy network:** state → logits over the actions → softmax → sample an action.
  **Mask illegal actions** by setting their logits to −∞; for example, you can't check when facing a bet.
- **REINFORCE (policy gradient):** increase log π(a|s) in proportion to how much better than expected the reward was:
  `loss = −mean(log π(a|s) · (r − baseline))`.
  The **baseline** (the average reward, or better a learned **value network** V(s)) doesn't bias the gradient but massively reduces the noise.
- **Entropy bonus:** a small reward for keeping the policy random enough to keep exploring.
- **PPO** (what we'll use in weeks 3–4) = REINFORCE with a learned value baseline (actor-critic) + GAE advantages + a clipped update so the policy never jumps too far in one step. It's the standard, robust choice.
- **Self-play:** training only against the 5 reference bots overfits to them. Add frozen copies of your own past policies to the opponent pool (a "league").

**Exercise 3 teaches three lessons I hit myself while building it:**
1. **Design the environment so decisions matter.** At 10 bb deep against that calling range, pushing *any* hand had EV ≈ −0.5 bb, the same as folding.
   The agent "learned" to push everything and the problem was unlearnable. At 20 bb the decisions matter and it solves it.
2. **Saturation.** Once π(push) ≈ 1, the gradient for a hand is ∝ π(1−π) ≈ 0, so the policy stops learning there. Entropy bonuses and learning rates exist for this reason.
3. **Variance costs data.** With `--exact` (expected rewards) the agent reaches 99.7% agreement with the best response; with real sampled outcomes, 98.2% in the same number of steps.
   Real poker rewards are ±20 bb for a decision worth 0.1 bb, so the real project needs big batches and a value baseline.

## 6. How this repo works

```
vendor/engine_game.py   the official engine (No-Limit Hold'em rules, side pots); don't modify
vendor/refbots/         the 5 reference bots (all simple heuristics)
pokerdl/sim.py          in-process match simulator, ~10k hands/s, same semantics as the official match runner
pokerdl/cards.py        card encoding (113-dim input) + Monte Carlo equity with eval7
pokerdl/preflop.py      the 169 starting hands, combos, features (used by the exercises)
scripts/gen_equity_data.py   → data/equity_*.npz     (labels for the equity net)
scripts/train_equity.py      → bots/v0/data/equity_net.npz (PyTorch training + numpy export)
scripts/evaluate.py          benchmark: bb/100 ± 95% CI at 6-max tables
tools/precheck.py            official validator rules + its test states, before submitting
bots/v0/bot.py          baseline bot: equity net + pot-odds rules + opponent tracker
bots/v1/bot.py          current submission: EV bot with opponent modelling (docs/v1-design.md)
```

```bash
python scripts/evaluate.py bots/v0/bot.py --matches 300   # v0 ≈ +29 bb/100 vs the reference field
python tools/precheck.py bots/v1/bot.py path/to/fullhouse-engine/sandbox/validator.py
```

## You're ready for week 2 when you can…
- [ ] explain why "call if equity > pot odds" ignores implied odds, and why equity vs a *random* hand overestimates you when a tight player raises
- [ ] say how many matches you need before believing a +5 bb/100 improvement
- [ ] write the 4-line training loop and the numpy forward pass from memory
- [ ] explain what the baseline in REINFORCE does, and why PPO adds a value network
- [ ] list the observation features and action set you'd give a policy network for full 6-max play

## Further reading
- PyTorch basics tutorial: https://pytorch.org/tutorials/beginner/basics/intro.html
- OpenAI Spinning Up (policy gradients → PPO, clear maths): https://spinningup.openai.com
- Brown & Sandholm, *Superhuman AI for multiplayer poker* (Pluribus), Science 2019. Read sections 1–3.
- Brown et al., *Deep Counterfactual Regret Minimization*, 2019 (arXiv 1811.00164): the deep-learning route to GTO poker
- MIT Pokerbots (a similar competition that also uses eval7; their lecture material is good): https://pokerbots.org
