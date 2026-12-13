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
- [x] Dataset: 668k decisions from 500 simulated matches, with each bot's true hand (7 Dec)
- [x] Network: DeepSets history encoder + action head → P(fold / passive / aggressive); val loss 0.326 vs 0.675 baseline;
      in-context learning: 0.573 with no history → 0.270 after 96 past actions (7 Dec)
- [x] Plugged into bot v2 (Bayesian range updates + fold / re-raise predictions): **v2 beats v1 by ≈ +72 ± 34 bb per match** (7 Dec)
- [x] **Your part:** the 5 TODOs in `pokerdl/oppnet_model.py` (7 Dec). First try 5/7 checks; fixed: mean over
      real actions (not padded length), numpy encoder used the head instead of φ, missing `np_head`.
      Trains to val loss 0.3261 with your code (solution 0.3262)
- [ ] One experiment from the guide (attention pooling, GRU, no history dropout...), logged in the results table

## Week 2 bis: 8 Dec · A benchmark we can trust ✅
- [x] Opponent pool with **14 real public FullHouse 2026 bots** (1st of ~500 in qualifiers, 4th in the final,
      Deep CFR 12th/500+, ...) + our v1, fetched by `tools/fetch_opponents.py`; table kinds final / qualifier / mixed
- [x] **Exactly reproducible** paired matches (v2 vs identical v2 = 0.0; it was +26.6 ± 47 of pure noise before)
- [x] All-in luck adjustment (AIVAT-style, from the GTO Wizard Benchmark paper)
- [x] **Finding: v2 loses to v1 on the strong field (−123 ± 70 bb/match)**: the neural opponent model is overfit
      to our synthetic training bots. Details: `docs/benchmark.md`
- [x] Why (9 Dec): ablations show the **network's range updates** did the damage (+82.6 ± 70 bb/match without them);
      the network scored 0.607 on real bots' actions vs 0.330 on synthetic ones
- [x] Retrained on synthetic + real-bot data, 4 bots held out: real 0.607 → 0.423, unseen bots 0.617 → 0.430,
      synthetic unchanged (0.331). **v2 vs v1: −123 → +19 ± 80 bb/match**; held-out tables −31 ± 100
- [x] **Unknown bots (9 Dec):** 72 public bots / 6 authors, leave-one-author-out: a never-seen author costs
      only +0.039 loss (≈10%); old synthetic-only network 0.604 → 0.484 on unseen authors' bots.
      On tables of 21 unseen bots, v2 +260 and v1 +249 bb/match (difference +12 ± 76). Per-opponent trust
      (network vs frequency model, Bayesian weight) added: no measurable effect (−15 ± 72), kept as a safeguard.
      v2 network now trained on everything (synthetic 0.326, 72-bot field 0.393)
- [x] Long local benchmark (12 Dec): `scripts/long_bench.py`, resumable, time budget, ~12k pairs a night on the Mac
- [x] **v2 vs v1, 18,000 pairs (13 Dec): −1.5 ± 5.2 bb/match: no difference.** final +4.6 ± 9.2, qualifier
      −3.0 ± 9.0, unseen −6.1 ± 9.0. The neural opponent model adds nothing measurable over v1; v1 wins slightly
      more pairs (4,392 vs 4,139, sign test p = 0.006) and more tables (8,234 vs 7,946)

## Week 4: Strategy gaps (started 9 Dec)
- [x] Diagnosis tools: `strategy_profile.py` (frequencies by hand strength and position vs the top bots),
      `calibrate.py` on strong tables (predicted vs actual folds and EVs for bets, steals and calls)
- [x] **Preflop limping bug fixed (9 Dec):** raises were charged the full "cost of busting" (~160bb) whenever
      a re-raise could come, so AA scored −24bb for a UTG open. Top-30% hands now raised UTG 10% → 38%,
      CO 44% → 66%, BTN 58% → 90%; +23 ± 74 bb/match (all-strong tables +110 ± 104). Same bug in v1 (frozen)
- [x] Steals and frequent flop bets checked: profitable here (v2 under-estimates folds), so kept
- [x] **Calls in big flop/turn pots are overrated by ~15–20bb** (river calls are accurate). A one-sided
      next-street lookahead for calls made v2 raise instead (−33 ± 71) → off. **Checked 10 Dec, dropped:**
      the marginal calls a better model would fold are break-even (lowest third −1.8 ± 8.0 bb, middle +0.2);
      folding every big-pot call predicted < 20bb would gain +2.3 ± 14.3 bb/match. The overestimate sits in
      the clearly good calls (+32.5 bb each actual), where it changes no decision
- [ ] AQo / 99-type hands still limp UTG: no value for the initiative a raise buys
- [x] Widen the test population (72 public bots, 6 authors)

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
| 7 Dec | v2 vs v1, paired | opponent population | ≈ +72 bb **per match** | 34 | 400 matches (two batches: +29.8 ± 48.9, +114.5 ± 47.9); network-only variant −3.9 ± 48.6 |
| 8 Dec | v2 vs v1, paired | **real FullHouse bots** (mixed tables) | −122.9 bb **per match** | 70.1 | 100 matches; strong tables −133 ± 84; v2 overfit to synthetic population |
| 9 Dec | v2 (network retrained on real bots) vs v1, paired | real FullHouse bots (mixed tables) | +19.1 bb **per match** | 79.6 | 80 matches; held-out bots only: −31.2 ± 100.5; old v2 network: −122.9 |
| 9 Dec | v2 (trust, network blind to these authors) vs v1, paired | **21 never-seen bots** (2 authors) | +11.8 bb **per match** | 75.9 | 80 matches; v2 +260, v1 +249 bb/match; trust on vs off −15.1 ± 71.5 |
| 9 Dec | v2 + preflop limping fix vs v2, paired | real FullHouse bots (mixed tables) | +23.2 bb **per match** | 74.1 | 80 matches; all-strong tables +109.8 ± 104.4; next-street lookahead for calls −32.7 ± 71.0 (off) |
| 13 Dec | v2 vs **londrwus / gunslinger** in the same seat, paired | real FullHouse bots (mixed tables) | **+148.5 / +140.0** bb **per match** | 77.4 / 85.5 | 80 matches each; v2 +230, londrwus +81, gunslinger +90 bb/match |
