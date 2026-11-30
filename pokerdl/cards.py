"""Card encoding + Monte Carlo equity (ground truth for the equity network)."""
import random

import eval7
import numpy as np

RANKS = "23456789TJQKA"
SUITS = "shdc"
ALL_STR = [r + s for r in RANKS for s in SUITS]           # index = rank*4 + suit
IDX = {c: i for i, c in enumerate(ALL_STR)}
ALL_E7 = [eval7.Card(c) for c in ALL_STR]
MAX_OPP = 5
N_FEATURES = 52 + 52 + 4 + MAX_OPP                        # hole, board, street, n_opponents


def encode(hole: list[str], board: list[str], n_opp: int) -> np.ndarray:
    """Raw input vector for the equity net: two 52-dim multi-hot vectors + one-hots."""
    x = np.zeros(N_FEATURES, dtype=np.float32)
    for c in hole:
        x[IDX[c]] = 1.0
    for c in board:
        x[52 + IDX[c]] = 1.0
    street = {0: 0, 3: 1, 4: 2, 5: 3}[len(board)]
    x[104 + street] = 1.0
    x[108 + min(max(n_opp, 1), MAX_OPP) - 1] = 1.0
    return x


def mc_equity(hole: list[str], board: list[str], n_opp: int, n_samples: int = 200,
              rng: random.Random | None = None) -> float:
    """Equity of `hole` vs n_opp uniformly random hands (ties split)."""
    rng = rng or random
    h = [ALL_E7[IDX[c]] for c in hole]
    b = [ALL_E7[IDX[c]] for c in board]
    used = set(hole) | set(board)
    deck = [ALL_E7[i] for i, c in enumerate(ALL_STR) if c not in used]
    need = 5 - len(b)
    k = need + 2 * n_opp
    ev = eval7.evaluate
    total = 0.0
    for _ in range(n_samples):
        draw = rng.sample(deck, k)
        full = b + draw[:need]
        me = ev(h + full)
        ties = 0
        lost = False
        for i in range(n_opp):
            s = ev(draw[need + 2 * i: need + 2 * i + 2] + full)
            if s > me:
                lost = True
                break
            if s == me:
                ties += 1
        if not lost:
            total += 1.0 / (ties + 1)
    return total / n_samples


def random_spot(rng: random.Random):
    """Random (hole, board, n_opp) with street mix weighted toward postflop."""
    n_board = rng.choices([0, 3, 4, 5], weights=[1, 2, 2, 2])[0]
    cards = rng.sample(ALL_STR, 2 + n_board)
    n_opp = rng.choices([1, 2, 3, 4, 5], weights=[4, 3, 2, 1, 1])[0]
    return cards[:2], cards[2:], n_opp
