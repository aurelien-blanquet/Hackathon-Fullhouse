"""
Exercise 3 — Your first poker RL agent: REINFORCE on push/fold.    (~1.5 h)

Game: heads-up, 20 big blinds deep. You are the small blind (posted 0.5bb).
You either FOLD (lose 0.5bb) or PUSH all-in. The big blind calls with a fixed
top-30% range. If called, the board runs out.

  reward(fold)               = -0.5
  reward(push, villain folds) = +1
  reward(push, called)        = +20 win / -20 lose / 0 split

The agent only sees its two cards and the (very noisy) reward. Because the
opponent is fixed, we can compute the exact best response and grade the agent.
This is exactly the structure of the real project: policy network -> sample
action -> noisy chip reward -> policy gradient. PPO (roadmap weeks 3-4) is
"REINFORCE + a learned baseline + clipped updates".

Run:  python training/ex3_reinforce_pushfold.py           (sampled rewards)
      python training/ex3_reinforce_pushfold.py --exact   (expected rewards: see the variance effect)
"""
import argparse
import random
import sys
from pathlib import Path

import eval7
import numpy as np
import torch
import torch.nn as nn

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pokerdl").is_dir())
sys.path.insert(0, str(ROOT))
from pokerdl.preflop import (ALL_COMBOS, FEATURES, HANDS, N_COMBOS, combos,  # noqa: E402
                             equity_table_vs_range, label_of, top_range)

STACK, SB, BB = 20.0, 0.5, 1.0
CALL_PCT = 0.30
HAND_IDX = {h: i for i, h in enumerate(HANDS)}
E7 = {c: eval7.Card(c) for pair in ALL_COMBOS for c in pair}
DECK = list(E7)
torch.manual_seed(0)


# ── the environment (given) ──────────────────────────────────────────────────
def setup():
    """Villain range = top 30% by heads-up equity; exact EV table for grading."""
    cache = ROOT / "data" / "pushfold_tables.npz"
    pre_path = ROOT / "data" / "preflop_equity.npz"
    if not pre_path.exists():
        sys.exit("data/preflop_equity.npz missing: run exercise 2 first (it generates the preflop equities)")
    pre = np.load(pre_path)
    hu_equity = pre["y"].reshape(169, 5)[:, 0]
    ranking = [HANDS[i] for i in np.argsort(-hu_equity)]
    call_range = set(top_range(CALL_PCT, ranking))
    if cache.exists():
        eq_vs_range = np.load(cache)["eq"]
    else:
        print("computing equity vs calling range (one-off, ~20 s)...")
        eq_vs_range = equity_table_vs_range(sorted(call_range), n_samples=3000)
        np.savez(cache, eq=eq_vs_range)
    # P(villain calls | hero hand), with card removal (blockers)
    villain_range_combos = [c for lab in call_range for c in combos(lab)]
    p_call = np.zeros(169, dtype=np.float32)
    for i, h in enumerate(HANDS):
        hero = set(combos(h)[0])
        n_in = sum(1 for v in villain_range_combos if not hero & set(v))
        p_call[i] = n_in / 1225                                   # C(50,2) villain hands
    ev_push = (1 - p_call) * BB + p_call * (eq_vs_range * 2 * STACK - STACK)
    return call_range, ev_push


def play(hero, action, call_range, rng):
    """Simulate one hand for a concrete hero combo. Returns chip reward in bb."""
    if action == 0:
        return -SB
    rest = [c for c in DECK if c not in hero]
    v = rng.sample(rest, 2)
    if label_of(*v) not in call_range:
        return BB
    board = rng.sample([c for c in rest if c not in v], 5)
    b = [E7[c] for c in board]
    a = eval7.evaluate([E7[hero[0]], E7[hero[1]]] + b)
    d = eval7.evaluate([E7[v[0]], E7[v[1]]] + b)
    return STACK if a > d else -STACK if a < d else 0.0


# ── the agent ────────────────────────────────────────────────────────────────
class Policy(nn.Module):
    """30 hand features -> logit of P(push)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(30, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def reinforce_loss(logits, actions, rewards, entropy_coef=0.01):
    """REINFORCE with a baseline.
      advantage  A = (r - mean(r)) / std(r)          (baseline -> lower variance)
      loss       = -mean( log pi(a|s) * A ) - entropy_coef * mean(entropy)
    log pi(a|s) for a Bernoulli policy: use torch.distributions.Bernoulli(logits=...).log_prob(a)."""
    dist = torch.distributions.Bernoulli(logits=logits)
    adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    return -(dist.log_prob(actions) * adv).mean() - entropy_coef * dist.entropy().mean()


def grade(policy, ev_push):
    """Exact EV (bb/hand) of the greedy policy vs the best response, weighted by combos."""
    with torch.no_grad():
        push = torch.sigmoid(policy(torch.from_numpy(FEATURES))).numpy() > 0.5
    w = N_COMBOS / N_COMBOS.sum()
    ev_agent = (w * np.where(push, ev_push, -SB)).sum()
    best = ev_push > -SB
    ev_best = (w * np.where(best, ev_push, -SB)).sum()
    agree = (w * (push == best)).sum()
    return ev_agent, ev_best, agree, push


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true", help="use expected reward instead of a sampled hand")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ent", type=float, default=0.01, help="entropy bonus coefficient")
    a = ap.parse_args()

    call_range, ev_push = setup()
    rng = random.Random(0)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    feats = torch.from_numpy(FEATURES)

    for it in range(1, a.iters + 1):
        hands = [rng.choice(ALL_COMBOS) for _ in range(a.batch)]      # deal
        idx = torch.tensor([HAND_IDX[label_of(*h)] for h in hands])
        logits = policy(feats[idx])
        actions = torch.distributions.Bernoulli(logits=logits).sample()  # act
        if a.exact:
            r = [ev_push[i] if act else -SB for i, act in zip(idx.tolist(), actions.tolist())]
        else:
            r = [play(h, int(act), call_range, rng) for h, act in zip(hands, actions.tolist())]
        rewards = torch.tensor(r, dtype=torch.float32)                   # observe
        loss = reinforce_loss(logits, actions, rewards, a.ent)                  # learn
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 25 == 0 or it == 1:
            ev_a, ev_b, agree, _ = grade(policy, ev_push)
            print(f"iter {it:4d}  batch reward {rewards.mean():+.3f}  "
                  f"policy EV {ev_a:+.4f} bb/hand  (best {ev_b:+.4f})  agreement {agree:.1%}")

    ev_a, ev_b, agree, push = grade(policy, ev_push)
    print("\nPASS" if ev_b - ev_a < 0.01 else "\nNOT YET", f"(gap to best response {ev_b - ev_a:.4f} bb/hand)")
    best = ev_push > -SB
    wrong = [HANDS[i] for i in range(169) if push[i] != best[i]]
    print(f"agent pushes {(N_COMBOS * push).sum() / 1326:.0%} of hands, best response pushes "
          f"{(N_COMBOS * best).sum() / 1326:.0%}. Misclassified: {', '.join(wrong) or 'none'}")


if __name__ == "__main__":
    main()
