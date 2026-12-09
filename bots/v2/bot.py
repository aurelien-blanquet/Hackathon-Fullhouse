"""
poker-dl v1 — expected-value bot with online opponent modelling.

Every decision:
  1. SHADOW TABLE   replays the betting (current hand + every past hand in
                    match_action_log) exactly like the engine, so we know what
                    each opponent was facing when they acted.
  2. OPPONENT MODEL per-bot fold / call / raise frequencies by situation,
                    shrunk toward a population prior (cautious early, sharper
                    as evidence accumulates).
  3. RANGES         assumes bots play monotonically (stronger hand -> more
                    aggressive action): an opponent who raises 10% of the time
                    here holds roughly the top 10% of their range.
                    Each action reweights the 1326 possible hands.
  4. EV ENGINE      Monte Carlo vs those ranges; for every candidate action
                    (fold, check/call, several bet/raise sizes, all-in) it
                    computes the expected chips including FOLD EQUITY,
                    RE-RAISES, and IMPLIED / REVERSE-IMPLIED ODDS.
  5. DECIDE         take the action with the highest EV.

Self-contained (competition rule): numpy (+ eval7 if installed, else a pure-Python evaluator), weights in data/.
Design notes: docs/v1-design.md
"""
import math
import os
import random

try:
    import eval7                      # fast C evaluator (FullHouse sandbox has it)
except ImportError:                   # Chipzen allows numpy/scipy only -> pure-Python fallback
    eval7 = None
import numpy as np

BOT_NAME = "poker-dl v2"

# ════════════════════════════════════════════════════════════════════════════
# Tunable parameters (the "knobs"; see docs/v1-design.md)
# ════════════════════════════════════════════════════════════════════════════
N_SAMPLES = 400          # Monte Carlo samples per decision
PRIOR_K = 6.0            # pseudo-counts of the population prior per context
BLUFF_EPS = 0.12         # share of an opponent's actions NOT explained by hand strength
BAND_SOFTNESS = 0.04     # softness of the strength thresholds in the range model
FUTURE_BET_FRAC = 0.6    # size of a typical future bet, as a fraction of the pot (implied odds)
OOP_REALISATION = 0.95   # equity we actually realise when out of position on a passive line
MIN_EV_EDGE = 0.0        # extra chips an aggressive action must beat the passive one by
FOLD_LCB_Z = 0.0         # optional pessimism on fold frequencies (0 = off; calibration showed it backfires)
CALL_MULT_PRIOR = (1.0, 0.35)   # prior (mean, sd) of an opponent's call multiplier m
SURVIVAL_BB_PER_HAND = 0.4  # value of staying in the match: our expected edge per remaining hand (bb)
MATCH_HANDS = 400
NN_MIN_LIKELIHOOD = 0.02  # floor on P(action | hand) in range updates (robustness to surprises)
NN_ROBUST = True          # bets: worst EV over {neural model, v1's two hand-made models}
NN_RANGES = True          # use the network for Bayesian range updates (else v1's frequency ranges)
NN_PASSIVE = True         # use it for "who continues behind us" on passive preflop lines
NN_BETS = True            # use it for fold / re-raise predictions when we bet
NN_TRUST = True           # per opponent, weight the network by how well it has predicted THAT bot so far
TRUST_CAP = 8.0           # cap on the log-likelihood ratio, so trust can still move late in the match
LOOKAHEAD = False         # flop/turn calls: model the bettor betting again next street. Off: -32.7 +- 71.0 bb/match;
                          # penalising calls alone turned calls into raises (needs the same lookahead for raises)
OVERBET_CAP = 2.5        # never put in more than this x (pot + call) at once...
SHORT_STACK_BB = 20      # ...unless the effective stack is this short (then shoving is normal)
COMMIT_K = 0.0           # off: FullHouse test -12.7 +- 43.9 bb/match at 2.5 (fold prob x (1 - COMMIT_K * share committed))
PUSH_FOLD_BB = 12        # preflop, at <= this many big blinds effective: raise = all-in only

SB, BB = 50, 100
RNG = random.Random(20270101)
NPR = np.random.default_rng(20270101)

# ════════════════════════════════════════════════════════════════════════════
# Cards, equity network (numpy forward pass)
# ════════════════════════════════════════════════════════════════════════════
DATA_DIR = os.environ.get("BOT_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
_W = np.load(os.path.join(DATA_DIR, "equity_net.npz"), allow_pickle=False)
LAYERS = [(_W[f"W{i}"], _W[f"b{i}"]) for i in range(len(_W.files) // 2)]

_OPP_PATH = os.path.join(DATA_DIR, "oppnet.npz")
OPPNET = dict(np.load(_OPP_PATH, allow_pickle=False)) if os.path.exists(_OPP_PATH) else None
HIST = 96

RANKS, SUITS = "23456789TJQKA", "shdc"
CARDS = [r + s for r in RANKS for s in SUITS]              # index = rank*4 + suit
IDX = {c: i for i, c in enumerate(CARDS)}


# ── pure-Python 7-card evaluator (same ordering as eval7: higher is better) ──
def _build_eval_tables():
    straight = [-1] * 8192
    top5 = [0] * 8192
    pop = [0] * 8192
    for m in range(8192):
        pop[m] = bin(m).count("1")
        for hi in range(12, 3, -1):                      # A-high down to 6-high
            if (m >> (hi - 4)) & 0x1F == 0x1F:
                straight[m] = hi
                break
        else:
            if m & 0x100F == 0x100F:                      # wheel A-2-3-4-5
                straight[m] = 3
        v, k = 0, 0
        for r in range(12, -1, -1):
            if m >> r & 1 and k < 5:
                v = v * 16 + r
                k += 1
        top5[m] = v << (4 * (5 - k))
    return straight, top5, pop


_STRAIGHT, _TOP5, _POP = _build_eval_tables()


def _py_evaluate(cards):
    """cards: card indices (rank*4 + suit), 5 to 7 of them. Returns an int, higher = better.
    Category << 20 | kickers (one 4-bit nibble per rank)."""
    rc = [0] * 13
    sb = [0, 0, 0, 0]
    for c in cards:
        r = c >> 2
        rc[r] += 1
        sb[c & 3] |= 1 << r
    mask = sb[0] | sb[1] | sb[2] | sb[3]
    flush = 0
    for m in sb:
        if _POP[m] >= 5:
            flush = m
    if flush:
        sf = _STRAIGHT[flush]
        if sf >= 0:
            return (8 << 20) | sf
    quads, trips, pairs = [], [], []
    for r in range(12, -1, -1):
        n = rc[r]
        if n == 4:
            quads.append(r)
        elif n == 3:
            trips.append(r)
        elif n == 2:
            pairs.append(r)
    if quads:
        q = quads[0]
        k = next(r for r in range(12, -1, -1) if rc[r] and r != q)
        return (7 << 20) | (q << 4) | k
    if trips and (len(trips) > 1 or pairs):
        p = max(trips[1] if len(trips) > 1 else -1, pairs[0] if pairs else -1)
        return (6 << 20) | (trips[0] << 4) | p
    if flush:
        return (5 << 20) | _TOP5[flush]
    st = _STRAIGHT[mask]
    if st >= 0:
        return (4 << 20) | st
    if trips:
        t = trips[0]
        ks = [r for r in range(12, -1, -1) if rc[r] and r != t][:2]
        return (3 << 20) | (t << 8) | (ks[0] << 4) | ks[1]
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        k = next(r for r in range(12, -1, -1) if rc[r] and r != p1 and r != p2)
        return (2 << 20) | (p1 << 8) | (p2 << 4) | k
    if pairs:
        p = pairs[0]
        ks = [r for r in range(12, -1, -1) if rc[r] and r != p][:3]
        return (1 << 20) | (p << 12) | (ks[0] << 8) | (ks[1] << 4) | ks[2]
    return _TOP5[mask]


if eval7 is not None:
    E7 = [eval7.Card(c) for c in CARDS]
    _evaluate = eval7.evaluate
else:
    E7 = list(range(52))
    _evaluate = _py_evaluate
COMBOS = np.array([(i, j) for i in range(52) for j in range(i + 1, 52)], dtype=np.int64)   # (1326, 2)
N_COMBOS = len(COMBOS)
CARD_IN_COMBO = np.zeros((52, N_COMBOS), dtype=bool)
CARD_IN_COMBO[COMBOS[:, 0], np.arange(N_COMBOS)] = True
CARD_IN_COMBO[COMBOS[:, 1], np.arange(N_COMBOS)] = True
STREET_LEN = {0: 0, 1: 3, 2: 4, 3: 5}
COMBO_ID = np.full((52, 52), -1, dtype=np.int64)
COMBO_ID[COMBOS[:, 0], COMBOS[:, 1]] = np.arange(N_COMBOS)
COMBO_ID[COMBOS[:, 1], COMBOS[:, 0]] = np.arange(N_COMBOS)


def _net(X):
    h = X
    for k, (W, b) in enumerate(LAYERS):
        h = h @ W + b
        if k < len(LAYERS) - 1:
            h = np.maximum(h, 0.0)
    return 1.0 / (1.0 + np.exp(-h[:, 0]))


_STRENGTH_CACHE = {}


def strength_all(board):
    """Strength of all 1326 hands on `board` (tuple of card indices), higher = better.
    Pre-river: equity vs one random hand from the equity net (includes drawing potential).
    River: exact hand rank (eval7 or the pure-Python evaluator). Combos that collide with the board get -1."""
    key = tuple(board)
    if key in _STRENGTH_CACHE:
        return _STRENGTH_CACHE[key]
    if len(board) == 5:
        b = [E7[c] for c in board]
        used = set(board)          # hands sharing a card with the board are impossible: never evaluate them
        s = np.array([-1.0 if i in used or j in used else _evaluate([E7[i], E7[j]] + b)
                      for i, j in COMBOS], dtype=np.float64)
    else:
        X = np.zeros((N_COMBOS, 113), dtype=np.float32)
        X[np.arange(N_COMBOS), COMBOS[:, 0]] = 1
        X[np.arange(N_COMBOS), COMBOS[:, 1]] = 1
        for c in board:
            X[:, 52 + c] = 1
        X[:, 104 + {0: 0, 3: 1, 4: 2}[len(board)]] = 1
        X[:, 108] = 1                                       # n_opp = 1
        s = _net(X).astype(np.float64)
    if board:
        s[CARD_IN_COMBO[list(board)].any(axis=0)] = -1.0
    if len(_STRENGTH_CACHE) > 64:
        _STRENGTH_CACHE.clear()
    _STRENGTH_CACHE[key] = s
    return s


def equity_vs_random(board, hole):
    """E(h): every combo's equity vs ONE random hand on this board (what a typical
    equity / pot-odds bot computes). River: exact = share of hands it beats."""
    if len(board) == 5:
        return absolute_percentiles(strength_all(tuple(board)), hole)
    e = strength_all(tuple(board)).copy()
    e[e < 0] = 0.0
    return e


def _equity_distribution():
    """CDF of E over random hands, per street (pre-river), from a few random boards."""
    r = random.Random(7)
    out = {0: np.sort(strength_all(()))}
    for street, k in ((1, 3), (2, 4)):
        vals = []
        for _ in range(3):
            b = tuple(sorted(r.sample(range(52), k)))
            v = strength_all(b)
            vals.append(v[v >= 0])
        out[street] = np.sort(np.concatenate(vals))
    return out


def e_cdf(street, x):
    """P(E < x) for a random hand on this street."""
    if street == 3:
        return float(np.clip(x, 0.0, 1.0))
    d = E_DIST[street]
    return float(np.searchsorted(d, x) / len(d))


# ════════════════════════════════════════════════════════════════════════════
# 1. SHADOW TABLE — replays betting exactly like engine/game.py
# ════════════════════════════════════════════════════════════════════════════
class Shadow:
    def __init__(self, start_stacks, dealer):
        self.n = len(start_stacks)
        self.dealer = dealer
        self.stack = list(start_stacks)
        self.bet = [0] * self.n
        self.folded = [False] * self.n
        self.allin = [False] * self.n
        self.street = 0
        self.pot = 0
        self.current_bet = 0
        self.min_raise = BB
        self.last_aggr = BB
        self.raises = 0                 # number of bets/raises on this street (blinds excluded)
        self.acted = set()              # seats that voluntarily acted this street
        self.done = False
        hu = self.n == 2
        self.sb = dealer if hu else (dealer + 1) % self.n
        self.bb = (dealer + 1) % self.n if hu else (dealer + 2) % self.n
        self._put(self.sb, min(SB, self.stack[self.sb]))
        self._put(self.bb, min(BB, self.stack[self.bb]))
        for s in (self.sb, self.bb):
            if self.stack[s] == 0:
                self.allin[s] = True
        self.needs = {s for s in range(self.n) if self.active(s)}

    def active(self, s):
        return not self.folded[s] and not self.allin[s] and self.stack[s] > 0

    def _put(self, s, amt):
        amt = max(0, min(amt, self.stack[s]))
        self.stack[s] -= amt
        self.bet[s] += amt
        self.pot += amt
        if self.bet[s] > self.current_bet:
            self.current_bet = self.bet[s]

    def context(self, s):
        owed = self.current_bet - self.bet[s]
        return {"street": self.street, "owed": owed, "pot": self.pot, "raises": self.raises,
                "frac": owed / max(1, self.pot - owed), "n_in": sum(not f for f in self.folded)}

    def normalize(self, s, act, amount):
        """Mirror of PokerEngine._validate: what the engine actually does with a raw action."""
        act = str(act or "fold").lower().strip()
        try:
            amount = int(amount or 0)
        except (TypeError, ValueError):
            amount = 0
        if act not in ("check", "call", "raise", "all_in"):
            return "fold", 0
        owed = self.current_bet - self.bet[s]
        if act in ("check", "call"):
            return ("check", 0) if owed == 0 else ("call", owed)
        if act == "raise":
            amount = max(amount, self.current_bet + self.min_raise)
            if amount - self.bet[s] >= self.stack[s]:
                return "all_in", self.stack[s] + self.bet[s]
            return "raise", amount
        return "all_in", self.stack[s] + self.bet[s]

    def apply(self, s, act, amount):
        """Apply a NORMALIZED action. Returns 'aggr' | 'call' | 'check' | 'fold'."""
        self.needs.discard(s)
        self.acted.add(s)
        kind = act
        if act == "fold":
            self.folded[s] = True
        elif act == "call":
            self._put(s, min(self.current_bet - self.bet[s], self.stack[s]))
            if self.stack[s] == 0:
                self.allin[s] = True
        elif act in ("raise", "all_in"):
            prev = self.current_bet
            target = amount if act == "raise" else self.stack[s] + self.bet[s]
            self._put(s, min(target - self.bet[s], self.stack[s]))
            if self.stack[s] == 0:
                self.allin[s] = True
            size = self.current_bet - prev
            kind = "aggr" if size > 0 else "call"
            if size > 0:
                self.raises += 1
            if size >= self.last_aggr:
                self.last_aggr = size
                self.min_raise = size
                self.needs = {p for p in range(self.n) if self.active(p) and p != s}
        if sum(not f for f in self.folded) == 1:
            self.done = True
            return kind
        if not any(p in self.needs and self.active(p) for p in range(self.n)):
            self._next_street()
        return kind

    def _next_street(self):
        self.bet = [0] * self.n
        self.current_bet = 0
        self.min_raise = BB
        self.last_aggr = BB
        self.raises = 0
        self.acted = set()
        self.street += 1
        if self.street > 3 or not any(self.active(p) for p in range(self.n)):
            self.done = True
            return
        self.needs = {p for p in range(self.n) if self.active(p)}


# ════════════════════════════════════════════════════════════════════════════
# 1b. SITUATION FEATURES — what an opponent was facing, as a vector.
#     Shared by the dataset generator (pokerdl/oppdata.py) and the bot: the
#     network must see exactly the same encoding in training and in play.
# ════════════════════════════════════════════════════════════════════════════
N_SIT = 15
N_EVENT = N_SIT + 3          # situation + one-hot action (fold, passive, aggressive)


def situation_features(street, owed, pot, raises, n_in, rel_pos, stack):
    """street 0-3; owed = chips to call; pot incl. all bets; raises = bets/raises this
    street before this action; n_in = players not folded; rel_pos = 0 (first to act
    postflop) .. 1 (button); stack = chips behind before acting."""
    x = np.zeros(N_SIT, dtype=np.float32)
    x[street] = 1.0
    x[4] = float(owed > 0)
    x[5] = owed / (pot + owed) if owed > 0 else 0.0
    x[6] = math.log1p(owed / BB) / 5
    x[7] = min(owed / max(1, pot - owed), 4.0) / 4
    x[8] = min(raises, 3) / 3
    x[9] = n_in / 6
    x[10] = rel_pos
    x[11] = math.log1p(stack / BB) / 5
    x[12] = math.log1p(stack / max(1, pot)) / 3
    x[13] = float(street == 0 and raises == 0)
    x[14] = float(owed > 0 and owed >= stack)
    return x


def rel_position(seat, dealer, n):
    return ((seat - dealer - 1) % n) / max(1, n - 1)


def action_class(kind):
    """Shadow.apply kind -> 0 fold, 1 passive (check/call), 2 aggressive (bet/raise)."""
    return {"fold": 0, "check": 1, "call": 1, "aggr": 2}[kind]


# neural opponent model, numpy forward (trained by scripts/train_oppnet.py)
def nn_encode_history(events):
    """Style vector z of an opponent from their past actions (DeepSets mean-pool)."""
    w = OPPNET
    n = len(events)
    d = w["eW1"].shape[1]
    if n == 0:
        return np.zeros(d + 1, dtype=np.float32)
    h = np.asarray(events, dtype=np.float32)
    h = np.maximum(h @ w["eW0"] + w["eb0"], 0)
    h = np.maximum(h @ w["eW1"] + w["eb1"], 0)
    return np.concatenate([h.mean(axis=0), [np.log1p(n) / 5]]).astype(np.float32)


def nn_action_probs(sit, E, z):
    """P(fold, passive, aggressive) for K hands: sit (N_SIT,) or (K, N_SIT), E (K,)."""
    w = OPPNET
    K = len(E)
    sit = np.broadcast_to(sit, (K, N_SIT))
    x = np.concatenate([sit, np.stack([E, E - sit[:, 5]], 1), np.broadcast_to(z, (K, len(z)))], 1)
    h = np.maximum(x @ w["hW0"] + w["hb0"], 0)
    h = np.maximum(h @ w["hW1"] + w["hb1"], 0)
    logits = h @ w["hW2"] + w["hb2"]
    if sit[0, 4] < 0.5:
        logits[:, 0] = -1e9
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


OPP_EVENTS = {}      # bot_id -> list of event vectors (situation + one-hot action), match order
_Z_CACHE = {}


def opp_z(bot_id):
    ev = OPP_EVENTS.get(bot_id, [])
    key = (bot_id, len(ev))
    if key not in _Z_CACHE:
        _Z_CACHE[key] = nn_encode_history(ev[-HIST:])
    return _Z_CACHE[key]


# ════════════════════════════════════════════════════════════════════════════
# 2. OPPONENT MODEL — frequencies by situation, shrunk toward a population prior
# ════════════════════════════════════════════════════════════════════════════
# context -> prior frequencies. "face" contexts: [fold, call, raise]; "open": [check, bet]
POP_PRIOR = {
    ("pf", 0): [0.62, 0.13, 0.25],       # preflop, unopened pot (only blinds in)
    # preflop facing one raise, by size of what they must call: <=4bb, <=12bb, <=30bb, more
    ("pf", 1, 0): [0.60, 0.30, 0.10],
    ("pf", 1, 1): [0.72, 0.21, 0.07],
    ("pf", 1, 2): [0.85, 0.12, 0.03],
    ("pf", 1, 3): [0.92, 0.08, 0.00],
    # preflop facing a re-raise or more
    ("pf", 2, 0): [0.50, 0.38, 0.12],
    ("pf", 2, 1): [0.58, 0.32, 0.10],
    ("pf", 2, 2): [0.72, 0.24, 0.04],
    ("pf", 2, 3): [0.85, 0.15, 0.00],
    ("pfopt",): [0.80, 0.20],            # big blind option, nobody raised: [check, raise]
    ("open",): [0.62, 0.38],             # postflop, not facing a bet: [check, bet]
    ("face", 0): [0.30, 0.55, 0.15],     # postflop facing a small bet (< 40% pot)
    ("face", 1): [0.42, 0.47, 0.11],     # 40-80% pot
    ("face", 2): [0.52, 0.40, 0.08],     # 80-130% pot
    ("face", 3): [0.62, 0.33, 0.05],     # overbet / all-in
}
PARENT = {("pf", 1, 1): ("pf", 0), ("pf", 1, 0): ("pf", 1, 1), ("pf", 1, 2): ("pf", 1, 1),
          ("pf", 1, 3): ("pf", 1, 2), ("pf", 2, 1): ("pf", 1, 1), ("pf", 2, 0): ("pf", 2, 1),
          ("pf", 2, 2): ("pf", 2, 1), ("pf", 2, 3): ("pf", 2, 2),
          ("face", 0): ("face", 1), ("face", 2): ("face", 1), ("face", 3): ("face", 2)}


def pf_key(raises, to_call):
    if raises == 0:
        return ("pf", 0)
    b = to_call / BB
    return ("pf", min(raises, 2), 0 if b <= 4 else 1 if b <= 12 else 2 if b <= 30 else 3)


def context_key(ctx):
    if ctx["street"] == 0:
        if ctx["owed"] == 0:
            return ("pfopt",)
        return pf_key(ctx["raises"], ctx["owed"])
    if ctx["owed"] == 0:
        return ("open",)
    f = ctx["frac"]
    return ("face", 0 if f < 0.4 else 1 if f < 0.8 else 2 if f < 1.3 else 3)


def action_slot(key, kind):
    if key[0] in ("open", "pfopt"):
        return 1 if kind == "aggr" else 0
    return {"fold": 0, "call": 1, "check": 1, "aggr": 2}[kind]


M_GRID = np.linspace(0.3, 2.5, 45)


class OppModel:
    def __init__(self):
        self.counts = {}    # bot_id -> {context: [counts]}
        self.face = {}      # bot_id -> list of (street, pot_odds, continued) when facing a bet/raise
        self._m_cache = {}

    def record_face(self, bot_id, street, pot_odds, continued):
        self.face.setdefault(bot_id, []).append((street, pot_odds, continued))
        self._m_cache.pop(bot_id, None)

    def call_mult(self, bot_id):
        """Fit m in 'continues iff E(hand) >= m * pot_odds' by maximum a posteriori
        over every bet this opponent has faced: learning their algorithm."""
        if bot_id in self._m_cache:
            return self._m_cache[bot_id]
        mu, sd = CALL_MULT_PRIOR
        ll = -0.5 * ((M_GRID - mu) / sd) ** 2
        for street, po, cont in self.face.get(bot_id, [])[-150:]:
            for j, mm in enumerate(M_GRID):
                g = min(0.995, max(0.005, e_cdf(street, mm * po)))
                ll[j] += math.log(1 - g) if cont else math.log(g)
        m = float(M_GRID[int(np.argmax(ll))])
        self._m_cache[bot_id] = m
        return m

    def record(self, bot_id, key, kind):
        c = self.counts.setdefault(bot_id, {}).setdefault(key, [0.0] * len(POP_PRIOR[key]))
        c[action_slot(key, kind)] += 1

    def n_obs(self, bot_id):
        return sum(sum(v) for v in self.counts.get(bot_id, {}).values())

    def freqs(self, bot_id, key, fold_lcb=False):
        """Hierarchical shrinkage: own counts in this context, shrunk toward the
        player's estimate in the neighbouring (parent) context, itself shrunk
        toward the population prior.
        fold_lcb=True returns a PESSIMISTIC fold frequency (lower confidence bound):
        used when computing fold equity, so we only bluff once the data supports it."""
        prior = POP_PRIOR[key]
        parent = PARENT.get(key)
        mine = self.counts.get(bot_id, {})
        if parent is not None and parent in mine and key[0] in ("pf", "face"):
            pc = mine[parent]
            pn = sum(pc)
            pp = POP_PRIOR[parent]
            pest = [(pc[i] + PRIOR_K * pp[i]) / (pn + PRIOR_K) for i in range(len(pp))]
            # one-way transfer: a player who CONTINUES more than average in the parent
            # context is assumed looser here too; folding more there proves nothing here
            ratio = min(1.0, pest[0] / pp[0])
            prior = [prior[0] * ratio] + [p * (1 - prior[0] * ratio) / max(1e-9, 1 - prior[0])
                                          for p in prior[1:]]
        c = mine.get(key, [0.0] * len(prior))
        n = sum(c)
        f = [(c[i] + PRIOR_K * prior[i]) / (n + PRIOR_K) for i in range(len(prior))]
        if fold_lcb and key[0] in ("pf", "face"):
            se = math.sqrt(f[0] * (1 - f[0]) / (n + PRIOR_K + 1))
            low = max(0.0, f[0] - FOLD_LCB_Z * se)
            moved = f[0] - low
            f = [low, f[1] + moved] + f[2:]
        return f


# ════════════════════════════════════════════════════════════════════════════
# 3. RANGES — monotone frequency -> hand-range reweighting
# ════════════════════════════════════════════════════════════════════════════
def _sig(x):
    return 1.0 / (1.0 + np.exp(-x / BAND_SOFTNESS))


def percentiles(weights, strength):
    """Percentile (0 = weakest, 1 = strongest) of every combo inside a weighted range."""
    order = np.argsort(strength, kind="stable")
    w = weights[order]
    tot = w.sum()
    u = np.empty(N_COMBOS)
    if tot <= 0:
        u[order] = np.linspace(0, 1, N_COMBOS)
        return u
    u[order] = (np.cumsum(w) - 0.5 * w) / tot
    return u


def absolute_percentiles(strength, hole):
    """Percentile of every combo among ALL hands still possible (only dead cards removed).
    Rule bots act on absolute hand strength, so their thresholds live on this scale:
    a player whose range is already capped (e.g. after checking) folds MORE, not the
    same fraction."""
    base = (strength >= 0).astype(np.float64)
    base[CARD_IN_COMBO[list(hole)].any(axis=0)] = 0.0
    return percentiles(base, strength)


def update_range(weights, u, key, kind, freqs):
    """Bayesian reweighting: P(action | hand) = (1-eps)*[hand in the action's strength band] + eps*freq.
    `u` = absolute strength percentile of every combo (see absolute_percentiles)."""
    weights *= range_likelihood(u, key, kind, freqs)
    return weights


def freq_prob(key, kind, freqs):
    """Frequency model's probability of this action (not knowing the hand)."""
    if key[0] in ("open", "pfopt"):
        return freqs[1] if kind == "aggr" else freqs[0]
    return {"fold": freqs[0], "call": freqs[1], "check": freqs[1], "aggr": freqs[2]}[kind]


def range_likelihood(u, key, kind, freqs):
    """v1's P(action | hand) for every combo (strength-band model)."""
    if key[0] in ("open", "pfopt"):
        p_bet = freqs[1]
        lo, hi = (1 - p_bet, 1.0) if kind == "aggr" else (0.0, 1 - p_bet)
        f = freqs[1] if kind == "aggr" else freqs[0]
    else:
        p_fold, p_call, p_raise = freqs
        bands = {"fold": (0.0, p_fold), "call": (p_fold, 1 - p_raise), "check": (p_fold, 1 - p_raise),
                 "aggr": (1 - p_raise, 1.0)}
        lo, hi = bands[kind]
        f = {"fold": p_fold, "call": p_call, "check": p_call, "aggr": p_raise}[kind]
    band = (_sig(u - lo) if lo > 0 else 1.0) * (_sig(hi - u) if hi < 1 else 1.0)
    return (1 - BLUFF_EPS) * band + BLUFF_EPS * f


# ════════════════════════════════════════════════════════════════════════════
# Match memory (module globals persist for the whole 400-hand match)
# ════════════════════════════════════════════════════════════════════════════
E_DIST = _equity_distribution()
E_GRID = {st: np.quantile(d, np.linspace(0.02, 0.98, 32)).astype(np.float32) for st, d in E_DIST.items()}
TRUST = {}               # bot_id -> log P(actions | network) - log P(actions | frequency model)
MODEL = OppModel()


def nn_trust(bot_id):
    """Posterior weight of the network vs the frequency model for this opponent (0.5 = no evidence)."""
    return 1.0 / (1.0 + math.exp(-TRUST.get(bot_id, 0.0)))
SNAPSHOTS = {}           # hand_num -> (start_stacks by seat, dealer, seat->bot_id)
PROCESSED = set()        # hand_nums already folded into MODEL
MY_ID = None


def _hand_num(state):
    try:
        return int(str(state.get("hand_id", "")).rsplit("_h", 1)[1])
    except (IndexError, ValueError):
        log = state.get("match_action_log") or []
        return (log[-1]["hand_num"] + 1) if log else 0


def _snapshot(state):
    players = state["players"]
    log = state["action_log"]
    sb = next((e["seat"] for e in log if e["action"] == "small_blind"), None)
    if sb is None:
        return None
    n = len(players)
    dealer = sb if n == 2 else (sb - 1) % n
    stacks = [p["stack"] + p["bet_this_street"] for p in players]
    return stacks, dealer, {p["seat"]: p["bot_id"] for p in players}


def _learn_from_log(match_log, current_hand):
    """Replay every completed hand we have a snapshot for and record each opponent action."""
    by_hand = {}
    for e in match_log:
        h = e.get("hand_num")
        if h is not None and h < current_hand and h not in PROCESSED and h in SNAPSHOTS:
            by_hand.setdefault(h, []).append(e)
    for h, entries in sorted(by_hand.items()):
        PROCESSED.add(h)
        stacks, dealer, seat_ids = SNAPSHOTS[h]
        try:
            sh = Shadow(stacks, dealer)
            for e in entries:
                s = e["seat"]
                if sh.done or s >= sh.n:
                    break
                act, amt = sh.normalize(s, e.get("action"), e.get("amount"))
                ctx = sh.context(s)
                key = context_key(ctx)
                sit = situation_features(ctx["street"], ctx["owed"], ctx["pot"], ctx["raises"], ctx["n_in"],
                                         rel_position(s, dealer, sh.n), sh.stack[s])
                kind = sh.apply(s, act, amt)
                bid = e.get("bot_id")
                if bid != MY_ID and NN_TRUST and OPPNET is not None:
                    # score both models on this action BEFORE learning from it
                    grid = E_GRID.get(ctx["street"], E_GRID[max(E_GRID)])
                    p_nn = float(nn_action_probs(sit, grid, opp_z(bid)).mean(axis=0)[action_class(kind)])
                    p_fr = float(freq_prob(key, kind, MODEL.freqs(bid, key)))
                    t = TRUST.get(bid, 0.0) + math.log(max(p_nn, 1e-3)) - math.log(max(p_fr, 1e-3))
                    TRUST[bid] = max(-TRUST_CAP, min(TRUST_CAP, t))
                if e.get("bot_id") != MY_ID:
                    ev = np.zeros(N_EVENT, dtype=np.float32)
                    ev[:N_SIT] = sit
                    ev[N_SIT + action_class(kind)] = 1.0
                    OPP_EVENTS.setdefault(e.get("bot_id"), []).append(ev)
                if e.get("bot_id") != MY_ID:
                    MODEL.record(e.get("bot_id"), key, kind)
                    if ctx["owed"] > 0 and (ctx["street"] > 0 or ctx["raises"] > 0):
                        po = ctx["owed"] / (ctx["pot"] + ctx["owed"])
                        MODEL.record_face(e.get("bot_id"), ctx["street"], po, kind != "fold")
        except Exception:  # never let bookkeeping crash a decision
            continue
    for h in [h for h in SNAPSHOTS if h < current_hand - 5]:
        SNAPSHOTS.pop(h, None)


# ════════════════════════════════════════════════════════════════════════════
# 4. EV ENGINE
# ════════════════════════════════════════════════════════════════════════════
def _rank(cards):
    return _evaluate([E7[c] for c in cards])


def simulate(hole, board, opps, n):
    """Sample opponent hands from their ranges + board runouts.
    Returns our final rank (n,), opp final ranks (n,m), opp combo ids (n,m), ahead_now (n,)."""
    m = len(opps)
    dead = set(hole) | set(board)
    probs = []
    for o in opps:
        w = o["weights"].copy()
        w[CARD_IN_COMBO[list(dead)].any(axis=0)] = 0.0
        tot = w.sum()
        pr = w / tot if tot > 0 else None
        if pr is not None and not np.all(np.isfinite(pr)):
            pr = None                                  # degenerate range -> uniform fallback below
        probs.append(pr)
    my_final = np.empty(n)
    opp_final = np.empty((n, m))
    kid = np.empty((n, m), dtype=np.int64)
    ahead = np.ones(n, dtype=bool)
    need = 5 - len(board)
    deck = [c for c in range(52) if c not in dead]
    draws = [NPR.choice(N_COMBOS, size=n * 3, p=p) if p is not None else None for p in probs]
    for r in range(n):
        used = set(dead)
        hands = []
        for i in range(m):
            pick = None
            if draws[i] is not None:
                for t in range(3):
                    c = COMBOS[draws[i][r * 3 + t]]
                    if c[0] not in used and c[1] not in used:
                        pick = (int(c[0]), int(c[1]))
                        break
            if pick is None:                       # fallback: uniform hand
                avail = [c for c in deck if c not in used]
                a, b = RNG.sample(avail, 2)
                pick = (a, b)
            used.update(pick)
            hands.append(pick)
            kid[r, i] = COMBO_ID[pick[0], pick[1]]
        rest = [c for c in deck if c not in used]
        full = list(board) + RNG.sample(rest, need)
        my_final[r] = _rank(list(hole) + full)
        for i, h in enumerate(hands):
            opp_final[r, i] = _rank(list(h) + full)
        if board:
            me_now = _rank(list(hole) + list(board))
            ahead[r] = all(me_now >= _rank(list(h) + list(board)) for h in hands)
    return my_final, opp_final, kid, ahead


def _can_bust(st, cont):
    """Could the continuing opponents take our whole stack? (someone covers us)"""
    mine = st["my_stack"] + st["my_bet"]
    covers = np.array([o["stack"] + o["bet"] >= mine for o in st["opps"]], dtype=bool)
    return bool((cont & covers[None, :]).any()) if len(covers) else False


def _share(my_final, opp_final, cont):
    """Our share of the pot in each sample given which opponents continue (n,m bool)."""
    best = np.where(cont, opp_final, -1.0).max(axis=1) if opp_final.shape[1] else np.full(len(my_final), -1.0)
    ties = (np.where(cont, opp_final, -2.0) == my_final[:, None]).sum(axis=1)
    return np.where(my_final > best, 1.0, np.where(my_final == best, 1.0 / (1 + ties), 0.0))


def evaluate_actions(st, sim):
    """EV (in chips, relative to folding now) of every legal candidate action."""
    my_final, opp_final, kid, ahead = sim
    opps = st["opps"]
    m = len(opps)
    upct = np.stack([o["u"][kid[:, i]] for i, o in enumerate(opps)], axis=1) if m else np.zeros((len(my_final), 0))
    evr = np.stack([o["E"][kid[:, i]] for i, o in enumerate(opps)], axis=1) if m else np.zeros((len(my_final), 0))
    pot, owed, my_bet, my_stack = st["pot"], st["owed"], st["my_bet"], st["my_stack"]
    street = st["street"]
    pre_river = street < 3
    n = len(my_final)

    # implied odds: chips won later when we improve, lost later when we get outdrawn
    eff_after_call = max(0, min(my_stack - owed, max([o["stack"] for o in opps] or [0])))
    fb = min(FUTURE_BET_FRAC * (pot + owed), eff_after_call)
    pay = float(np.mean([1 - MODEL.freqs(o["id"], ("face", 1))[0] for o in opps])) if opps else 0
    agg = float(np.mean([MODEL.freqs(o["id"], ("open",))[1] for o in opps])) if opps else 0

    # who continues on a passive line: already-committed players stay; preflop players who
    # still have to act continue with their (estimated) entering frequency
    cont_passive = np.ones((n, m), dtype=bool)
    extra_passive = np.zeros(n)
    U = NPR.random((n, max(m, 1)))           # common random numbers for every candidate action
    st["U"] = U
    st["V"] = NPR.random((n, max(m, 1)))     # ... and for "too committed to fold"
    nn_now = {}                              # network's P(action) for to-act opponents facing the current bet
    if OPPNET is not None and NN_PASSIVE:
        for i, o in enumerate(opps):
            if o["to_act"] and not o["allin"]:
                owed_i = st["current_bet"] - o["bet"]
                sit = situation_features(street, owed_i, pot, st["raises"], st["n_in"], o["rel"], o["stack"])
                nn_now[i] = nn_action_probs(sit, evr[:, i], o["z"])
    if street == 0:
        for i, o in enumerate(opps):
            if o["to_act"]:
                if i in nn_now:
                    c = U[:, i] >= nn_now[i][:, 0]
                else:
                    f = MODEL.freqs(o["id"], pf_key(st["raises"], st["current_bet"] - o["bet"]))
                    c = upct[:, i] >= f[0]
                cont_passive[:, i] = c
                extra_passive += c * min(st["current_bet"] - o["bet"], o["stack"])
    win = _share(my_final, opp_final, cont_passive)
    io = 0.0
    if pre_river and street > 0:
        won_now = ahead
        ppot = np.mean(~won_now & (win > 0.5))
        npot = np.mean(won_now & (win < 0.5))
        io = fb * (ppot * pay - npot * agg)
    realise = 1.0 if st["in_position"] or street == 3 else OOP_REALISATION

    # pressure: on a passive line, players who still act after us may bet/raise
    # (those in the top of their range by their aggression frequency). In those
    # samples we either fold or pay a further bet; we choose on average.
    call_amt = min(owed, my_stack)
    pressure = np.zeros(n, dtype=bool)
    for i, o in enumerate(opps):
        if not o["to_act"] or o["allin"]:
            continue
        if i in nn_now:
            pressure |= U[:, i] > 1 - nn_now[i][:, 2]
            continue
        if street == 0:
            p_aggr = MODEL.freqs(o["id"], pf_key(st["raises"], st["current_bet"] - o["bet"]))[2]
        elif owed == 0:
            p_aggr = MODEL.freqs(o["id"], ("open",))[1]
        else:
            frac = (st["current_bet"] - o["bet"]) / max(1, pot - (st["current_bet"] - o["bet"]))
            p_aggr = MODEL.freqs(o["id"], ("face", 0 if frac < 0.4 else 1 if frac < 0.8 else 2 if frac < 1.3 else 3))[2]
        pressure |= upct[:, i] >= 1 - p_aggr
    base_pot = pot + call_amt + extra_passive
    passive_rows = realise * win * base_pot - call_amt + io
    if pressure.any():
        extra = min(max(2 * BB, 0.75 * (pot + call_amt)), max(0, my_stack - call_amt))
        cont_rows = win * (base_pot + 2 * extra) - call_amt - extra
        ev_pressure = max(-call_amt, float(cont_rows[pressure].mean()))
        passive_rows = np.where(pressure, ev_pressure, passive_rows)
    # lookahead (calls on flop/turn): whoever bet often bets again next street, mostly with the
    # top of their range plus some bluffs. Then we pay another bet or give up; like a real
    # player we cannot see the next card first, so we pick what is better ON AVERAGE.
    # (calibration showed one-street EVs overrating flop/turn calls in big pots by 15-20bb)
    if LOOKAHEAD and owed > 0 and street in (1, 2) and my_stack > call_amt:
        W = NPR.random((n, max(m, 1)))
        barrel = np.zeros(n, dtype=bool)
        bettor_stack = 0
        for i, o in enumerate(opps):
            if o["allin"] or o["bet"] < st["current_bet"] or o["stack"] <= 0:
                continue
            pb = MODEL.freqs(o["id"], ("open",))[1]
            barrel |= (upct[:, i] >= 1 - pb * (1 - BLUFF_EPS)) | (W[:, i] < pb * BLUFF_EPS)
            bettor_stack = max(bettor_stack, o["stack"])
        barrel &= ~pressure
        B = min(FUTURE_BET_FRAC * base_pot, my_stack - call_amt, bettor_stack)
        if barrel.any() and B > 0:
            pay_rows = realise * win * (base_pot + 2 * B) - call_amt - B
            ev_barrel = max(-call_amt, float(pay_rows[barrel].mean()))
            passive_rows = np.where(barrel, ev_barrel, passive_rows)
    evs = {}
    if owed == 0:
        evs[("check", 0)] = float(passive_rows.mean())
    else:
        p_bust = 0.0
        if call_amt >= my_stack and _can_bust(st, cont_passive):
            p_bust = float(np.mean(win == 0))
        evs[("call", 0)] = float(passive_rows.mean()) - p_bust * st["future_value"]
        evs[("fold", 0)] = 0.0

    # aggressive candidates
    cap_total = my_stack + my_bet
    max_opp_total = max([o["stack"] + o["bet"] for o in opps] or [0])
    cap = min(cap_total, max_opp_total)
    if my_stack > owed and cap > st["current_bet"]:
        sizes = []
        if street == 0:
            if st["raises"] == 0:
                limpers = st["limpers"]
                sizes = [(2.5 + limpers) * BB, (3 + limpers) * BB, (4 + limpers) * BB]
            else:
                sizes = [st["current_bet"] * 3, st["current_bet"] * 4]
        else:
            base = pot + owed
            sizes = [my_bet + owed + f * base for f in (0.33, 0.5, 0.75, 1.0, 1.5)]
        totals = sorted({int(min(max(s, st["min_raise_to"]), cap)) for s in sizes} | {int(cap)})
        # no giant overbets: big pots are built over several streets, and huge sizes are
        # exactly where our opponent models are least reliable (no data on them)
        limit = my_bet + owed + OVERBET_CAP * (pot + owed)
        if cap - my_bet > SHORT_STACK_BB * BB:
            totals = [T for T in totals if T <= limit] or totals[:1]
        if street == 0 and cap <= PUSH_FOLD_BB * BB:
            totals = [int(cap)]          # short stack: all-in or nothing (no raise-then-fold)
        for T in totals:
            ev = _ev_raise(T, st, my_final, opp_final, upct, evr, io)
            evs[("all_in" if T >= cap_total else "raise", T)] = ev
    return evs


FOLD_PRED = {}


def _ev_raise(T, st, my_final, opp_final, upct, evr, io):
    """EV of raising to T, ROBUST to which opponent model is right.

    Two models of when an opponent continues against our bet:
      A. frequencies : they fold the weakest `fold%` of hands, the % measured in
                       this situation and bet-size bucket (no assumption about why)
      B. pot odds    : they continue iff equity-vs-random >= m * pot odds, with
                       their call multiplier m fitted on every bet they faced
    Bots differ (some ignore bet size, some are pure pot-odds players), and when we
    extrapolate to sizes they have rarely faced the two models disagree. We take
    the WORSE EV of the two (ambiguity aversion): when they agree it costs nothing.
    """
    opps = st["opps"]
    m = len(opps)
    n = len(my_final)
    pot, my_bet = st["pot"], st["my_bet"]
    add = T - my_bet
    street = st["street"]
    fold_a = np.zeros((n, m), dtype=bool)
    fold_b = np.zeros((n, m), dtype=bool)
    fold_nn = np.zeros((n, m), dtype=bool)
    rr_nn = np.zeros((n, m), dtype=bool)
    rr_band = np.zeros((n, m), dtype=bool)
    call_add = np.zeros(m)
    for i, o in enumerate(opps):
        if o["allin"]:
            continue                                     # can't fold or raise any more
        to_call = T - o["bet"]
        if street == 0:
            key = pf_key(st["raises"] + 1, to_call)
        else:
            frac = to_call / max(1, pot + add)
            key = ("face", 0 if frac < 0.4 else 1 if frac < 0.8 else 2 if frac < 1.3 else 3)
        pf, pc, pr = MODEL.freqs(o["id"], key, fold_lcb=FOLD_LCB_Z > 0)
        if o["stack"] <= to_call:                       # calling puts them all-in: no re-raise
            pr, pc = 0.0, pc + pr
        fold_a[:, i] = upct[:, i] < pf
        pot_odds = to_call / (pot + add + to_call)
        fold_b[:, i] = evr[:, i] < MODEL.call_mult(o["id"]) * pot_odds
        rr_band[:, i] = upct[:, i] >= 1 - pr
        call_add[i] = min(to_call, o["stack"])
        if OPPNET is not None and NN_BETS:
            sit = situation_features(street, to_call, pot + add, st["raises"] + 1, st["n_in"], o["rel"], o["stack"])
            pr_nn = nn_action_probs(sit, evr[:, i], o["z"])
            u = st["U"][:, i]
            fold_nn[:, i] = u < pr_nn[:, 0]
            rr_nn[:, i] = (u > 1 - pr_nn[:, 2]) & (o["stack"] > to_call)
            if NN_TRUST and nn_trust(o["id"]) < 0.5:      # network reads this bot worse: v1's model
                fold_nn[:, i] = fold_a[:, i]
                rr_nn[:, i] = rr_band[:, i] & ~fold_a[:, i]

    # an opponent who already put a big share of their stack in rarely folds:
    # keep each would-be fold only with probability (1 - COMMIT_K * committed)
    keep_fold = np.ones((n, m), dtype=bool)
    for i, o in enumerate(opps):
        keep = max(0.0, 1.0 - COMMIT_K * o.get("committed", 0.0))
        if keep < 1.0:
            keep_fold[:, i] = st["V"][:, i] < keep

    mine = st["my_stack"] + my_bet
    covers = np.array([o["stack"] + o["bet"] >= mine for o in opps], dtype=bool)
    results = []
    if OPPNET is None or not NN_BETS:
        models = [(fold_a, rr_band & ~fold_a), (fold_b, rr_band & ~fold_b)]
    elif NN_ROBUST:
        models = [(fold_nn, rr_nn), (fold_a, rr_band & ~fold_a), (fold_b, rr_band & ~fold_b)]
    else:
        models = [(fold_nn, rr_nn)]
    for fold, rr in models:
        fold = fold & keep_fold
        cont = ~fold
        all_fold = ~cont.any(axis=1)
        any_rr = rr.any(axis=1) & ~all_fold
        final_pot = pot + add + (cont * call_add[None, :]).sum(axis=1)
        win = _share(my_final, opp_final, cont)
        called_ev = win * final_pot - add + (io if street < 3 else 0.0)
        # re-raise branch: villain makes it ~3x (capped by stacks); we decide call/fold on average
        ev_rr = 0.0
        if any_rr.any():
            rr_total = min(3 * T, mine)
            rr_pot = pot + add + (rr_total - T) * 2 + (cont * call_add[None, :]).sum(axis=1)
            call_branch = (win * rr_pot - (rr_total - my_bet))[any_rr].mean()
            ev_rr = max(-add, call_branch)
        out = np.where(all_fold, pot, called_ev)
        out = np.where(any_rr, ev_rr, out)
        # survival: going broke forfeits our edge in every remaining hand
        covered = (cont & covers[None, :]).any(axis=1)
        lose = win == 0
        p_bust = 0.0
        if T >= mine:
            p_bust = float(np.mean(covered & lose & ~all_fold))
        elif any_rr.any() and ev_rr > -add and min(3 * T, mine) >= mine:
            # we call a re-raise only to bust if that re-raise puts us all-in
            # (bug fixed 9 Dec: charged on every re-raise, so premium hands limped)
            p_bust = float(np.mean(any_rr & covered & lose))
        results.append((float(out.mean()) - p_bust * st["future_value"], float(all_fold.mean())))
    ev, p_fold = min(results)
    FOLD_PRED[T] = p_fold                      # kept for calibration checks
    return ev


# ════════════════════════════════════════════════════════════════════════════
# 5. DECIDE
# ════════════════════════════════════════════════════════════════════════════
def build_situation(state):
    """Reconstruct the current hand (ranges, who still acts, position) from state."""
    me = state["seat_to_act"]
    players = state["players"]
    n = len(players)
    board = [IDX[c] for c in state["community_cards"]]
    hole = [IDX[c] for c in state["your_cards"]]
    hn = _hand_num(state)
    snap = SNAPSHOTS.get(hn)
    weights = {p["seat"]: np.ones(N_COMBOS) for p in players if p["seat"] != me}
    for w in weights.values():
        w[CARD_IN_COMBO[hole].any(axis=0)] = 0.0
    raises, limpers = 0, 0
    acted = set()
    if snap is not None:
        stacks, dealer, seat_ids = snap
        sh = Shadow(stacks, dealer)
        for e in state["action_log"]:
            if e["action"] in ("small_blind", "big_blind"):
                continue
            s = e["seat"]
            if sh.done:
                break
            ctx = sh.context(s)
            key = context_key(ctx)
            street_board = tuple(board[:STREET_LEN[ctx["street"]]])
            sit = situation_features(ctx["street"], ctx["owed"], ctx["pot"], ctx["raises"], ctx["n_in"],
                                     rel_position(s, dealer, n), sh.stack[s])
            kind = sh.apply(s, e["action"], e.get("amount") or 0)
            if s != me and kind != "fold" and s in weights:
                if OPPNET is not None and NN_RANGES:
                    # Bayes: weight of each possible hand *= P(this action | hand, their style)
                    p = nn_action_probs(sit, equity_vs_random(list(street_board), hole), opp_z(seat_ids.get(s)))
                    lik = np.maximum(p[:, action_class(kind)], NN_MIN_LIKELIHOOD)
                    if NN_TRUST:
                        w = nn_trust(seat_ids.get(s))
                        u_abs = absolute_percentiles(strength_all(street_board), hole)
                        lik = w * lik + (1 - w) * range_likelihood(u_abs, key, kind, MODEL.freqs(seat_ids.get(s), key))
                    weights[s] *= lik
                    top = weights[s].max()
                    if top > 0:
                        weights[s] /= top          # keep weights O(1): no underflow over long hands
                else:
                    u_abs = absolute_percentiles(strength_all(street_board), hole)
                    update_range(weights[s], u_abs, key, kind, MODEL.freqs(seat_ids.get(s), key))
        raises, acted = sh.raises, set(sh.acted)
        limpers = sum(1 for e in state["action_log"] if e["action"] == "call") if sh.street == 0 else 0
        dealer_seat = dealer
    else:
        sb = next((e["seat"] for e in state["action_log"] if e["action"] == "small_blind"), 0)
        dealer_seat = sb if n == 2 else (sb - 1) % n

    u = absolute_percentiles(strength_all(tuple(board)), hole)
    e_now = equity_vs_random(board, hole)
    opps = []
    for p in players:
        s = p["seat"]
        if s == me or p["is_folded"]:
            continue
        w = weights[s]
        start_stack = snap[0][s] if snap is not None and s < len(snap[0]) else p["stack"] + p["bet_this_street"]
        committed = max(0.0, 1.0 - p["stack"] / max(1, start_stack))      # share of their stack already in
        opps.append({"id": p["bot_id"], "seat": s, "weights": w, "u": u, "E": e_now, "committed": committed,
                     "stack": p["stack"], "bet": p["bet_this_street"], "allin": p["is_all_in"],
                     "to_act": s not in acted and not p["is_all_in"],
                     "rel": rel_position(s, dealer_seat, n),
                     "z": opp_z(p["bot_id"]) if OPPNET is not None else None})
    # in position = nobody still in the hand acts after us on later streets
    order = [(dealer_seat + k) % n for k in range(1, n + 1)]       # postflop order, button last
    live = [s for s in order if s == me or any(o["seat"] == s for o in opps)]
    in_position = bool(live) and live[-1] == me
    return {"street": {"preflop": 0, "flop": 1, "turn": 2, "river": 3}[state["street"]],
            "pot": state["pot"], "owed": state["amount_owed"], "my_bet": state["your_bet_this_street"],
            "my_stack": state["your_stack"], "current_bet": state["current_bet"],
            "min_raise_to": state["min_raise_to"], "raises": raises, "limpers": limpers,
            "opps": opps, "in_position": in_position, "hole": hole, "board": board,
            "future_value": SURVIVAL_BB_PER_HAND * BB * max(0, MATCH_HANDS - 1 - hn),
            "n_in": sum(not p["is_folded"] for p in players)}


def decide(state):
    global MY_ID
    if state.get("type") == "warmup":
        return {"action": "check"}
    me = state["seat_to_act"]
    MY_ID = next((p["bot_id"] for p in state["players"] if p["seat"] == me), MY_ID)
    hn = _hand_num(state)
    if hn not in SNAPSHOTS and state["street"] == "preflop":
        snap = _snapshot(state)
        if snap is not None:
            SNAPSHOTS[hn] = snap
    _learn_from_log(state.get("match_action_log") or [], hn)

    st = build_situation(state)
    if not st["opps"]:
        return {"action": "check"} if st["owed"] == 0 else {"action": "call"}
    sim = simulate(st["hole"], st["board"], st["opps"], N_SAMPLES)
    evs = evaluate_actions(st, sim)
    passive = ("check", 0) if st["owed"] == 0 else ("call", 0)
    best = max(evs, key=lambda a: evs[a] - (MIN_EV_EDGE if a[0] in ("raise", "all_in") else 0))
    if st["owed"] > 0 and evs[passive] < 0 and evs.get(("fold", 0), 0) >= evs[best]:
        best = ("fold", 0)
    act, amt = best
    if act == "raise":
        return {"action": "raise", "amount": int(amt)}
    return {"action": act}
