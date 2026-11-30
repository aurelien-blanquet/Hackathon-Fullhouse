"""The 169 canonical preflop hands ("AA", "AKs", "AKo", ...) + helpers used by the training exercises."""
import random

import eval7
import numpy as np

RANKS = "23456789TJQKA"
SUITS = "shdc"


def _labels():
    out = []
    for i in range(12, -1, -1):
        for j in range(i, -1, -1):
            hi, lo = RANKS[i], RANKS[j]
            if i == j:
                out.append(hi + lo)
            else:
                out += [hi + lo + "s", hi + lo + "o"]
    return out


HANDS = _labels()                       # 169 labels
assert len(HANDS) == 169


def combos(label):
    """All concrete 2-card combos for a label: pairs 6, suited 4, offsuit 12."""
    a, b = label[0], label[1]
    if a == b:
        return [(a + s1, b + s2) for i, s1 in enumerate(SUITS) for s2 in SUITS[i + 1:]]
    if label[2] == "s":
        return [(a + s, b + s) for s in SUITS]
    return [(a + s1, b + s2) for s1 in SUITS for s2 in SUITS if s1 != s2]


N_COMBOS = np.array([len(combos(h)) for h in HANDS], dtype=np.float32)   # sums to 1326


def label_of(c1, c2):
    r1, r2 = RANKS.index(c1[0]), RANKS.index(c2[0])
    if r1 < r2:
        c1, c2, r1, r2 = c2, c1, r2, r1
    if r1 == r2:
        return c1[0] + c2[0]
    return c1[0] + c2[0] + ("s" if c1[1] == c2[1] else "o")


def features(label):
    """30-dim feature vector: one-hot high rank (13), one-hot low rank (13), suited, pair, hi/12, lo/12."""
    x = np.zeros(30, dtype=np.float32)
    hi, lo = RANKS.index(label[0]), RANKS.index(label[1])
    x[hi] = 1
    x[13 + lo] = 1
    x[26] = float(len(label) == 3 and label[2] == "s")
    x[27] = float(hi == lo)
    x[28], x[29] = hi / 12, lo / 12
    return x


FEATURES = np.stack([features(h) for h in HANDS])   # (169, 30)

_E7 = {r + s: eval7.Card(r + s) for r in RANKS for s in SUITS}


def equity_vs_hands(hero, villain_hands, n_samples, rng):
    """Equity of a concrete hero combo vs a villain combo drawn uniformly from villain_hands."""
    h = [_E7[c] for c in hero]
    vs = [v for v in villain_hands if hero[0] not in v and hero[1] not in v]
    total = 0.0
    for _ in range(n_samples):
        v = rng.choice(vs)
        dead = set(hero) | set(v)
        deck = [c for k, c in _E7.items() if k not in dead]
        board = rng.sample(deck, 5)
        a = eval7.evaluate(h + board)
        b = eval7.evaluate([_E7[v[0]], _E7[v[1]]] + board)
        total += 1.0 if a > b else 0.5 if a == b else 0.0
    return total / n_samples


ALL_COMBOS = [c for h in HANDS for c in combos(h)]


def equity_table_vs_range(range_labels, n_samples=2000, seed=0):
    """Equity of each of the 169 hands vs a villain range (list of labels). Returns (169,) array."""
    rng = random.Random(seed)
    villain = [c for lab in range_labels for c in combos(lab)]
    return np.array([equity_vs_hands(combos(h)[0], villain, n_samples, rng) for h in HANDS],
                    dtype=np.float32)


def top_range(pct, ranking):
    """Top `pct` (0-1) of all 1326 combos, using `ranking` = labels ordered best-first."""
    out, n = [], 0
    for lab in ranking:
        if n >= pct * 1326:
            break
        out.append(lab)
        n += len(combos(lab))
    return out
