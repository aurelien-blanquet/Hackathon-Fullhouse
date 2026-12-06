"""
A population of opponent bots for testing, a stand-in for "other students' bots".

ParamBot is a rule bot driven by a handful of style parameters:
  play  : preflop relative strength needed to enter the pot
  open  : preflop relative strength needed to raise
  bet   : postflop relative strength needed to bet / raise for value
  bluff : probability of betting / raising anyway
  call  : multiplier on pot odds when deciding to call (low = calling station)
  size  : bet size as a fraction of the pot
  noise : probability of a uniformly random legal action ("human-like" noise)
"relative strength" = equity vs random hands x (number of opponents + 1); 1.0 = average.

Archetypes cover the classic styles; each match jitters them so no two tables are identical.
"""
import os
import random
from pathlib import Path

import numpy as np

from pokerdl.cards import encode
from pokerdl.sim import REFBOTS, load_bot

ROOT = Path(__file__).resolve().parent.parent
_W = np.load(ROOT / "bots" / "v0" / "data" / "equity_net.npz")
_LAYERS = [(_W[f"W{i}"], _W[f"b{i}"]) for i in range(len(_W.files) // 2)]


def _equity(hole, board, n_opp):
    h = encode(hole, board, n_opp)[None, :]
    for k, (W, b) in enumerate(_LAYERS):
        h = h @ W + b
        if k < len(_LAYERS) - 1:
            h = np.maximum(h, 0)
    return float(1 / (1 + np.exp(-h[0, 0])))


ARCHETYPES = {
    #            play  open  bet   bluff call  size  noise
    "nit":     (1.55, 1.80, 1.60, 0.02, 1.30, 0.60, 0.00),
    "tag":     (1.25, 1.50, 1.35, 0.08, 1.00, 0.66, 0.02),
    "lag":     (1.00, 1.20, 1.10, 0.22, 0.90, 0.75, 0.03),
    "station": (0.85, 2.20, 1.90, 0.02, 0.55, 0.50, 0.02),
    "maniac":  (0.70, 0.90, 0.90, 0.45, 0.75, 1.00, 0.05),
    "noisy":   (1.20, 1.50, 1.35, 0.10, 1.00, 0.66, 0.35),
}
# how common each style is assumed to be among student bots (maniacs are rare)
ARCHETYPE_WEIGHTS = [2, 3, 2, 2, 0.5, 1]     # nit, tag, lag, station, maniac, noisy
KEYS = ("play", "open", "bet", "bluff", "call", "size", "noise")


def jitter(params, rng, amount=0.12):
    return {k: v * (1 + rng.uniform(-amount, amount)) for k, v in zip(KEYS, params)}


def make_param_bot(p: dict, seed: int):
    rng = random.Random(seed)

    def decide(state):
        me = state["seat_to_act"]
        n_opp = max(1, sum(1 for q in state["players"] if q["seat"] != me and not q["is_folded"]))
        owed, pot = state["amount_owed"], state["pot"]
        cap = state["your_stack"] + state["your_bet_this_street"]

        def raise_to(total):
            total = int(max(total, state["min_raise_to"]))
            return {"action": "all_in"} if total >= cap else {"action": "raise", "amount": total}

        if rng.random() < p["noise"]:
            choice = rng.choice(["fold", "call", "raise"]) if owed else rng.choice(["check", "raise"])
            if choice == "raise":
                return raise_to(state["your_bet_this_street"] + owed + p["size"] * (pot + owed))
            return {"action": choice}

        eq = _equity(state["your_cards"], state["community_cards"], n_opp)
        rel = eq * (n_opp + 1)
        if state["street"] == "preflop":
            if rel > p["open"] or rng.random() < p["bluff"] / 3:
                return raise_to(max(3 * state["current_bet"], 250))
            if owed == 0:
                return {"action": "check"}
            if rel > p["play"]:
                return {"action": "call"}
            return {"action": "fold"}
        if rel > p["bet"] or rng.random() < p["bluff"]:
            return raise_to(state["your_bet_this_street"] + owed + p["size"] * (pot + owed))
        if owed == 0:
            return {"action": "check"}
        pot_odds = owed / (pot + owed)
        return {"action": "call"} if eq > pot_odds * p["call"] else {"action": "fold"}
    return decide


def sample_opponents(rng: random.Random, k: int = 5, v0_path: str | None = None):
    """k opponents: mostly jittered archetypes, sometimes reference bots or v0."""
    out = []
    for i in range(k):
        r = rng.random()
        if r < 0.70:
            name = rng.choices(list(ARCHETYPES), weights=ARCHETYPE_WEIGHTS)[0]
            out.append((f"{name}_{i}", "param", jitter(ARCHETYPES[name], rng)))
        elif r < 0.85 or v0_path is None:
            name = rng.choice(sorted(REFBOTS))
            out.append((f"{name}_{i}", "file", REFBOTS[name]))
        else:
            out.append((f"v0_{i}", "file", v0_path))
    return out


def instantiate(spec, seed):
    bid, kind, arg = spec
    if kind == "param":
        return make_param_bot(arg, seed)
    return load_bot(arg)
