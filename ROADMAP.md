# FullHouse poker bot: roadmap to end of January 2027

Goal: by **31 Jan 2027**, have a submittable 6-max NLHE bot whose core decisions come from
a policy network trained by self-play reinforcement learning. Along the way, learn the main
DL toolkit: supervised learning, PPO, self-play and numpy deployment.
Budget: about 6–8 h/week.

Event: London, Q1 2027. Exact dates are still TBD and will be emailed to registered students. **Register now:** https://tally.so/r/KpQkEk
Also join the Discord (https://discord.gg/KpK7WVnTds), because the 2027 environment is "in development" and the rules may change.

---

## Week 0: Sun 30 Nov (done in the kickoff session)
- [x] Fast in-process simulator (~10k hands/s) and a 6-max benchmark script (bb/100 ± CI)
- [x] Monte Carlo equity labels, an equity MLP trained in PyTorch, and export to numpy
- [x] Bot v0: equity net + pot-odds rules + opponent aggression tracker. Passes the official validator's rules.
- [x] Code on GitHub: https://github.com/aurelien-blanquet/Hackathon-Fullhouse
- [ ] **Before Week 1: do the crash course in `training/`** (≈ 5–6 h: poker maths, PyTorch, REINFORCE on push/fold)
  - [x] Exercise 1: poker maths (30 Nov)
  - [ ] Exercise 2: PyTorch basics
  - [ ] Exercise 3: REINFORCE push/fold
  - [ ] Step 4: read `bot/bot.py`, run `evaluate.py`

## Week 1: 1–7 Dec · Supervised learning, properly
*DL concepts: loss functions, label noise, data augmentation, overfitting, ablations.*
- [ ] Run ablations on the equity net and log them in a table: no augmentation vs suit augmentation, MSE vs BCE, network width, number of rollouts per label at fixed compute
- [ ] Try a permutation-invariant card encoder (DeepSets: embed each card, then sum) and compare it with the multi-hot MLP
- [ ] Target: validation MAE < 0.01 with inference under 1 ms in numpy
- [ ] Read: the Pluribus paper (Brown & Sandholm, *Science* 2019), sections 1–3

## Week 2: 8–14 Dec · RL environment
*DL concepts: MDP framing, observation and action design.*
- [ ] Wrap the simulator in a single-agent environment: the hero learns, and the other 5 seats are drawn from an opponent pool
- [ ] Abstract action set: fold, check/call, raise ½ pot, 1 pot, 2 pot, all-in
- [ ] Observation vector: equity-net outputs, pot odds, stack-to-pot ratio, position, street, number of opponents, this hand's action history, opponent stats
- [ ] Opponent pool: the 5 reference bots, v0, and **parameterised heuristic bots** (tight/loose × passive/aggressive, randomised per match)

## Weeks 3–4: 15–28 Dec · PPO actor-critic (core DL work)
*DL concepts: policy gradient, advantage estimation (GAE), entropy bonus, variance reduction.*
- [ ] Implement PPO from scratch in PyTorch (shared trunk, policy head and value head)
- [ ] Reward = chip change per hand in big blinds. Poker rewards are very noisy, so use big batches (≥ 50k decisions per update).
- [ ] Milestone A: beat v0 by a statistically significant margin (`evaluate.py`, 500+ matches)
- [ ] Self-play league: add frozen snapshots of the policy to the pool every N updates, so it doesn't just overfit to the reference bots

## Week 5: 29 Dec – 4 Jan · Adaptation
*Season 2 is said to reward "adaptation over memorisation".*
- [ ] Give the policy per-opponent features: VPIP, aggression frequency and fold-to-raise, all from `match_action_log`
- [ ] Train against randomly parameterised populations so the policy has to read opponents
- [ ] Optional: a small recurrent or attention encoder over the match action log

## Week 6: 5–11 Jan · Deployment hardening
- [ ] Export the policy to numpy and check numpy/torch parity
- [ ] Latency test under `taskset` with 0.5 CPU. Aim for less than 50 ms per decision.
- [ ] Edge cases: heads-up, short stacks, all-in runouts, busting out, odd `min_raise_to` values
- [ ] Official validator and the Docker sandbox (`USE_DOCKER=true`)

## Weeks 7–8: 12–31 Jan · Stretch goals + write-up
- [ ] Range-aware equity: equity against an estimated opponent range conditioned on their actions, instead of against random hands
- [ ] Optional comparison: Deep CFR or NFSP on heads-up
- [ ] Clean GitHub repo and a write-up (results table and learning curves), which can go on a CV and in quant interviews
- [ ] **31 Jan: final bot submitted as soon as the 2027 portal opens**

---

## Results log
| Date | Bot | Field | bb/100 | ± 95% | Notes |
|---|---|---|---|---|---|
| 30 Nov | v0 (equity MLP + rules) | 5 reference bots | +29.4 | 2.8 | 300 matches; Shark as hero in same seat ≈ +10. Equity net val MAE 0.0087 (river handled by direct MC) |
