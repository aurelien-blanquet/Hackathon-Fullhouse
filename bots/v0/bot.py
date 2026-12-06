"""
poker-dl bot v0 — equity network + pot-odds policy + light opponent modelling.

Phase 1 baseline. The decision rule here is hand-written; the plan is to
replace it with a learned policy network (Phase 2) while keeping the same
numpy-only inference path (PyTorch is not available in the sandbox).

Submission: zip this folder (bot.py at root + data/equity_net.npz).
"""
import os
import random

import eval7
import numpy as np

BOT_NAME = "poker-dl v0"

# ── load network weights once, at import time (allowed by the rules) ─────────
DATA_DIR = os.environ.get("BOT_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
_W = np.load(os.path.join(DATA_DIR, "equity_net.npz"), allow_pickle=False)
LAYERS = [(_W[f"W{i}"], _W[f"b{i}"]) for i in range(len(_W.files) // 2)]

RANKS = "23456789TJQKA"
SUITS = "shdc"
IDX = {r + s: i * 4 + j for i, r in enumerate(RANKS) for j, s in enumerate(SUITS)}
STREET_IDX = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
AGGRESSIVE = ("raise", "all_in")
RNG = random.Random(1234)


def equity(hole, board, street, n_opp):
    """Forward pass of the MLP in numpy: P(win) vs n_opp random hands."""
    x = np.zeros(113, dtype=np.float32)
    for c in hole:
        x[IDX[c]] = 1.0
    for c in board:
        x[52 + IDX[c]] = 1.0
    x[104 + STREET_IDX[street]] = 1.0
    x[108 + min(max(n_opp, 1), 5) - 1] = 1.0
    h = x
    for k, (W, b) in enumerate(LAYERS):
        h = h @ W + b
        if k < len(LAYERS) - 1:
            h = np.maximum(h, 0.0)
    return float(1.0 / (1.0 + np.exp(-h[0])))


E7 = {c: eval7.Card(c) for c in IDX}


def river_equity(hole, board, n_opp, n_samples=400):
    """On the river only opponents' cards are unknown: direct Monte Carlo is
    cheap (~2-5 ms) and fixes the net's errors on rare boards (e.g. quads on board)."""
    h = [E7[c] for c in hole]
    b = [E7[c] for c in board]
    used = set(hole) | set(board)
    deck = [E7[c] for c in IDX if c not in used]
    me = eval7.evaluate(h + b)
    total = 0.0
    for _ in range(n_samples):
        draw = RNG.sample(deck, 2 * n_opp)
        ties, lost = 0, False
        for i in range(n_opp):
            s = eval7.evaluate(draw[2 * i:2 * i + 2] + b)
            if s > me:
                lost = True
                break
            ties += s == me
        if not lost:
            total += 1.0 / (ties + 1)
    return total / n_samples


# ── opponent model: per-bot action frequencies, accumulated across hands ─────
class Tracker:
    def __init__(self):
        self.done_hands = set()
        self.stats = {}  # bot_id -> [n_actions, n_aggressive, n_fold]

    def update(self, match_log, current_hand):
        for e in match_log:
            h = e.get("hand_num")
            if h is None or h >= current_hand or h in self.done_hands:
                continue
            s = self.stats.setdefault(e["bot_id"], [0, 0, 0])
            s[0] += 1
            s[1] += e.get("action") in AGGRESSIVE
            s[2] += e.get("action") == "fold"
        for e in match_log:
            h = e.get("hand_num")
            if h is not None and h < current_hand:
                self.done_hands.add(h)

    def aggression(self, bot_id):
        n, agg, _ = self.stats.get(bot_id, [0, 0, 0])
        prior_n, prior_agg = 20, 0.2 * 20  # Bayesian prior: assume a normal player
        return (agg + prior_agg) / (n + prior_n)


TRACKER = Tracker()


def _hand_num(state):
    try:
        return int(str(state.get("hand_id", "")).rsplit("_h", 1)[1])
    except (IndexError, ValueError):
        log = state.get("match_action_log") or []
        return (log[-1]["hand_num"] + 1) if log else 0


def _raise(state, total):
    """Return a legal raise to `total` (or all-in if it would commit most of the stack)."""
    cap = state["your_stack"] + state["your_bet_this_street"]
    total = int(max(total, state["min_raise_to"]))
    if total >= 0.85 * cap:
        return {"action": "all_in"}
    return {"action": "raise", "amount": total}


def decide(state):
    if state.get("type") == "warmup":
        return {"action": "check"}

    hn = _hand_num(state)
    TRACKER.update(state.get("match_action_log") or [], hn)

    me = state["seat_to_act"]
    players = state["players"]
    n = len(players)
    street = state["street"]
    pot, owed = state["pot"], state["amount_owed"]
    log = state["action_log"]

    opp_in = [p for p in players if p["seat"] != me and not p["is_folded"]]
    n_opp = max(1, len(opp_in))

    # dealer is the seat before the small blind (heads-up: the SB is the dealer)
    sb = next((e["seat"] for e in log if e["action"] == "small_blind"), 0)
    dealer = sb if n == 2 else (sb - 1) % n
    position = ((me - dealer - 1) % n) / max(1, n - 1)  # 0 = first to act postflop, 1 = button

    # ── equity, discounted when non-maniac opponents have shown aggression ──
    if street == "river":
        eq = river_equity(state["your_cards"], state["community_cards"], min(n_opp, 5))
    else:
        eq = equity(state["your_cards"], state["community_cards"], street, n_opp)
    seat_to_id = {p["seat"]: p["bot_id"] for p in players}
    discount = 0.0
    for e in log:
        if e["seat"] != me and e["action"] in AGGRESSIVE:
            agg = TRACKER.aggression(seat_to_id.get(e["seat"]))
            discount += max(0.0, 0.45 - agg) / 0.45 * 0.35  # tight raiser -> strong range
    eq_adj = eq ** (1.0 + discount)

    fair = 1.0 / (n_opp + 1)
    rel = eq_adj / fair
    pot_odds = owed / (pot + owed) if owed > 0 else 0.0
    raises_this_street = sum(1 for e in log if e["action"] in AGGRESSIVE)  # rough

    # ── preflop ──
    if street == "preflop":
        bb = 100
        if rel > 1.55 and eq_adj > 0.30:
            if raises_this_street >= 3 and eq_adj < 0.62:
                return {"action": "call"} if eq_adj > pot_odds else {"action": "fold"}
            if state["current_bet"] <= bb:  # open
                limpers = sum(1 for e in log if e["action"] == "call")
                return _raise(state, 3 * bb + limpers * bb)
            return _raise(state, 3 * state["current_bet"])  # 3-bet
        if owed == 0:
            return {"action": "check"}
        if eq_adj > pot_odds + 0.04 and (rel > 1.05 or owed <= bb):
            return {"action": "call"}
        return {"action": "fold"}

    # ── postflop ──
    if rel > 1.7 and eq_adj > 0.55:
        if raises_this_street >= 3 and eq_adj < 0.85:
            return {"action": "call"} if owed > 0 else {"action": "check"}
        frac = 1.0 if eq_adj > 0.8 else 0.66
        total = state["your_bet_this_street"] + owed + frac * (pot + owed)
        return _raise(state, total)
    if owed == 0:
        if position > 0.6 and rel > 1.2 and RNG.random() < 0.5:
            return _raise(state, state["your_bet_this_street"] + 0.5 * pot)
        return {"action": "check"}
    if eq_adj > pot_odds * 1.1 + 0.03:
        return {"action": "call"}
    return {"action": "fold"}
