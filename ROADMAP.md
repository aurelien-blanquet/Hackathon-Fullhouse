# FullHouse poker bot: roadmap to end of January 2027

Goal: by **31 Jan 2027**, have a submittable 6-max NLHE bot that **learns each opponent's
algorithm during the match and exploits it** (decided 6 Dec), with deep learning where it pays:
the equity network, then a neural opponent model. PPO / self-play becomes a stretch goal.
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
  - [x] Exercise 2: PyTorch basics (6 Dec)
  - [x] Exercise 3: REINFORCE push/fold (6 Dec)
  - [ ] Step 4: read `bots/v0/bot.py`, run `evaluate.py`

## Week 1: 1–7 Dec · v1, the expected-value bot ✅ (6 Dec)
Strategy decided together: opponents are bots, so **learn their algorithm from `match_action_log`
within 400 hands** and exploit it more as evidence grows, on top of a bot that weighs every
parameter (equity, fold equity, implied odds). Details: `docs/v1-design.md`.
- [x] Shadow table: rebuilds betting context from raw logs, tested against the engine
- [x] Opponent model: per-bot frequencies by situation and bet size, with population priors; fitted call multiplier
- [x] Ranges from frequencies (monotone, absolute strength), Monte Carlo EV of every action
- [x] Survival cost, worse-of-two-models EV, overbet cap: found with diagnose / calibrate tools
- [x] **v1 beats v0 by +113 ± 42 bb per match; +66 bb/100 vs the reference bots**

## Weeks 2–3: 8–21 Dec · Neural opponent model (the deep learning core; your TODOs, ~1/3 of the code)
*DL concepts: sequence/set encoders, conditioning, cross-entropy on action prediction, in-context adaptation.*
- [ ] Dataset: simulate millions of decisions from a varied bot population, logging what each bot faced and did
- [ ] Network: reads an opponent's past actions in the match + the current situation + hand strength → P(fold / call / raise)
- [ ] Train in PyTorch, export to numpy, plug in place of the hand-made frequency tables and call multiplier
- [ ] Measure with `scripts/calibrate.py` and `scripts/compare.py` (target: beat v1)

## Week 4: 22 Dec – 4 Jan · Strategy gaps
- [ ] Preflop: model the future value of raising (initiative). v1 limps strong hands too often.
- [ ] Two-street lookahead for big pots
- [ ] Widen the test population (LLM-style bots, bots that randomise to avoid being read)

## Week 6: 5–11 Jan · Deployment hardening
- [ ] Latency test under `taskset` with 0.5 CPU (now ~9 ms median on a full core)
- [ ] Official validator and the Docker sandbox (`USE_DOCKER=true`)
- [ ] Re-check everything against the 2027 rules as soon as they are published

## Weeks 7–8: 12–31 Jan · Stretch goals + write-up
- [ ] Optional: PPO fine-tuning or self-play league on top of the opponent model
- [ ] Clean GitHub repo and a write-up (results table and learning curves), which can go on a CV and in quant interviews
- [ ] **31 Jan: final bot submitted as soon as the 2027 portal opens**

---

## Results log
| Date | Bot | Field | bb/100 | ± 95% | Notes |
|---|---|---|---|---|---|
| 30 Nov | v0 (equity MLP + rules) | 5 reference bots | +29.4 | 2.8 | 300 matches; Shark as hero in same seat ≈ +10. Equity net val MAE 0.0087 (river handled by direct MC) |
| 6 Dec | v1 (EV + opponent model) | 5 reference bots | +65.7 | 9.9 | 300 matches |
| 6 Dec | v1 vs v0, paired | opponent population | +113.3 bb **per match** | 42.3 | 300 matches on identical tables: v1 +282, v0 +169 bb per match |
