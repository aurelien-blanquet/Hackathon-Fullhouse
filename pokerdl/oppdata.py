"""
Dataset for the neural opponent model.

We simulate many 6-max matches between varied bots. Because WE run the
simulator, we know every bot's cards: for each decision we record

  situation  what the bot was facing (15 features, same encoding as the bot uses)
  E          the bot's true hand strength (equity vs one random hand)
  action     0 fold, 1 passive (check/call), 2 aggressive (bet/raise/all-in)

plus which (match, bot) it belongs to and the hand number, so the training
script can give the network that bot's EARLIER actions in the match as its
"history" (situations + actions only, never cards: exactly what a real bot
can observe through match_action_log).

  python scripts/gen_opp_data.py --matches 600 --out data/opp_train.npz
"""
from __future__ import annotations

import importlib.util
import os
import random
from pathlib import Path

import numpy as np

from pokerdl.population import ARCHETYPES, KEYS, jitter, make_param_bot
from pokerdl.sim import REFBOTS, PokerEngine, STARTING_STACK, load_bot

ROOT = Path(__file__).resolve().parent.parent


def load_v2():
    os.environ["BOT_DATA_DIR"] = str(ROOT / "bots" / "v2" / "data")
    spec = importlib.util.spec_from_file_location("v2data", ROOT / "bots" / "v2" / "bot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V2 = load_v2()

# Wider than the test population on purpose: the network must learn to READ a
# style from history, not memorise the handful of archetypes we evaluate on.
PARAM_RANGES = {"play": (0.6, 1.8), "open": (0.9, 2.3), "bet": (0.85, 2.1), "bluff": (0.0, 0.5),
                "call": (0.35, 1.6), "size": (0.3, 1.5), "noise": (0.0, 0.4)}


def random_bot_spec(rng: random.Random, v0_path: str):
    r = rng.random()
    if r < 0.60:
        return ("param", {k: rng.uniform(*PARAM_RANGES[k]) for k in KEYS})
    if r < 0.75:
        return ("param", jitter(ARCHETYPES[rng.choice(list(ARCHETYPES))], rng, 0.25))
    if r < 0.90:
        return ("file", REFBOTS[rng.choice(sorted(REFBOTS))])
    return ("file", v0_path)


# Real bots (tools/fetch_opponents.py) for training data. Four are held out entirely and
# only used for validation: they stand in for the unknown bots of the real competition.
REAL_HELDOUT = ["gunslinger", "zealous", "advit_hydra", "tw_modeler"]
REAL_P = 0.5                     # share of seats given to real bots in "real" matches


def real_names(which):
    from pokerdl.pool import ELITE, STRONG
    allr = ELITE + STRONG + ["v2"]
    return REAL_HELDOUT if which == "heldout" else [n for n in allr if n not in REAL_HELDOUT]


def all_real():
    """Every real bot (72 public + v1 + v2) with its author and a sampling weight
    1/sqrt(author size), so one prolific author does not dominate the data."""
    import sys as _s
    _s.path.insert(0, str(ROOT / "tools"))
    from fetch_opponents import AUTHOR
    auth = dict(AUTHOR, v1="ours", v2="ours")
    size = {a: sum(1 for x in auth.values() if x == a) for a in set(auth.values())}
    names = sorted(auth)
    return names, [auth[n] for n in names], [size[auth[n]] ** -0.5 for n in names]


def real_bot_spec(name):
    from pokerdl.pool import OWN, bot_path
    own = dict(OWN, v2=str(ROOT / "bots" / "v2" / "bot.py"))
    return ("file", own.get(name) or bot_path(name))


def gen_match(seed: int, n_hands: int = 400, real: str = "none"):
    """Play one match; return a list of decision records (dicts).
    real = none | train | heldout: give about half the seats to real bots of that split."""
    rng = random.Random(seed)
    v0 = str(ROOT / "bots" / "v0" / "bot.py")
    specs = [random_bot_spec(rng, v0) for _ in range(6)]
    labels = [("pop_param" if sp[0] == "param" else "pop_" + Path(sp[1]).parent.name) for sp in specs]
    if real == "all":                                    # 70% real seats, any author, names recorded
        names, _, w = all_real()
        for j in range(6):
            if rng.random() < 0.7:
                labels[j] = rng.choices(names, weights=w)[0]
                specs[j] = real_bot_spec(labels[j])
    elif real != "none":
        names = real_names(real)
        for j in range(6):
            if rng.random() < REAL_P:
                labels[j] = rng.choice(names)
                specs[j] = real_bot_spec(labels[j])
    random.seed(seed)                                    # real bots draw from the global RNGs
    np.random.seed(seed % 2**32)
    bots = []
    for i, (kind, arg) in enumerate(specs):
        bots.append(make_param_bot(arg, seed * 7 + i) if kind == "param" else load_bot(arg))
    ids = [f"s{seed}_b{i}" for i in range(6)]
    stacks = {b: STARTING_STACK for b in ids}
    records = []
    dealer = 0
    for h in range(n_hands):
        alive = [b for b in ids if stacks[b] > 0]
        if len(alive) < 2:
            break
        n = len(alive)
        d = dealer % n
        start = [stacks[b] for b in alive]
        eng = PokerEngine(f"m_h{h:04d}", alive, d, {b: stacks[b] for b in alive}, seed * 100003 + h)
        state = eng.start_hand()
        match_log = []
        while state["type"] == "action_request":
            seat = state["seat_to_act"]
            bid = alive[seat]
            # context exactly as an observer reconstructs it
            sh = V2.Shadow(start, d)
            for e in state["action_log"]:
                if e["action"] in ("small_blind", "big_blind"):
                    continue
                sh.apply(e["seat"], e["action"], e.get("amount") or 0)
            ctx = sh.context(seat)
            board = [V2.IDX[c] for c in state["community_cards"]]
            hole = [V2.IDX[c] for c in state["your_cards"]]
            E = float(V2.equity_vs_random(board, hole)[V2.COMBO_ID[hole[0], hole[1]]])
            sit = V2.situation_features(ctx["street"], ctx["owed"], ctx["pot"], ctx["raises"],
                                        ctx["n_in"], V2.rel_position(seat, d, n), sh.stack[seat])
            state["match_action_log"] = match_log[-200:]
            try:
                act = bots[ids.index(bid)](state)
            except Exception:
                act = {"action": "fold"}
            match_log.append({"hand_num": h, "seat": seat, "bot_id": bid,
                              "action": act.get("action"), "amount": act.get("amount")})
            a2, m2 = sh.normalize(seat, act.get("action"), act.get("amount"))
            kind = sh.apply(seat, a2, m2)
            records.append((ids.index(bid), h, sit, E, V2.action_class(kind)))
            state = eng.apply_action(seat, act)
        stacks.update(state["final_stacks"])
        dealer += 1
    return seed, records, labels


def pack(results):
    """Turn per-match records into flat arrays sorted by (match, bot, time), with
    hist_lo/hist_hi = the slice of rows that form each row's history (same bot,
    same match, EARLIER hands only)."""
    sits, Es, acts, groups, hands = [], [], [], [], []
    bot_of_group = []                                  # which bot each (match, seat) group is
    g = 0
    for res in results:
        seed, recs = res[0], res[1]
        labels = res[2] if len(res) > 2 else ["?"] * 6
        for b in range(6):
            bot_of_group.append(labels[b] if b < len(labels) else "?")
            mine = [r for r in recs if r[0] == b]
            for _, h, sit, E, a in mine:
                sits.append(sit)
                Es.append(E)
                acts.append(a)
                groups.append(g)
                hands.append(h)
            g += 1
    sits = np.array(sits, dtype=np.float32)
    Es = np.array(Es, dtype=np.float32)
    acts = np.array(acts, dtype=np.int64)
    # a few real bots fold when checking is free: that is a passive give-up, and the
    # network cannot predict "fold" when nothing is owed (it masks that option)
    acts[(acts == 0) & (sits[:, 4] <= 0.5)] = 1
    groups = np.array(groups, dtype=np.int64)
    hands = np.array(hands, dtype=np.int64)
    n = len(acts)
    hist_lo = np.empty(n, dtype=np.int64)
    hist_hi = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i
        while j < n and groups[j] == groups[i]:
            j += 1
        # rows i..j-1 belong to one (match, bot), in time order
        first_of_hand = {}
        for k in range(i, j):
            first_of_hand.setdefault(hands[k], k)
        for k in range(i, j):
            hist_lo[k] = i
            hist_hi[k] = first_of_hand[hands[k]]      # only earlier hands are history
        i = j
    return dict(sit=sits, E=Es, action=acts, group=groups, hand=hands, hist_lo=hist_lo, hist_hi=hist_hi,
                bot_of_group=np.array(bot_of_group, dtype="<U40"))


HU_LEVELS = [100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2000, 3000, 4000]   # big blind, +1 level / 15 hands


def gen_match_hu(seed: int, max_hands: int = 400):
    """Heads-up match with rising blinds, played to elimination (Chipzen format).
    The Chipzen adapter rescales every hand so the big blind is 100 chips; we do the
    same here, so rising blinds appear as shrinking stacks - exactly what the bot sees."""
    rng = random.Random(seed)
    v0 = str(ROOT / "bots" / "v0" / "bot.py")
    specs = [random_bot_spec(rng, v0) for _ in range(2)]
    bots = [make_param_bot(arg, seed * 7 + i) if kind == "param" else load_bot(arg)
            for i, (kind, arg) in enumerate(specs)]
    ids = [f"hu{seed}_b{i}" for i in range(2)]
    chips = {b: float(STARTING_STACK) for b in ids}
    records, match_log = [], []
    for h in range(max_hands):
        if min(chips.values()) <= 0:
            break
        x = 100.0 / HU_LEVELS[min(h // 15, len(HU_LEVELS) - 1)]       # real chips -> bb=100 chips
        scaled = {b: max(1, int(round(chips[b] * x))) for b in ids}
        d = h % 2
        start = [scaled[b] for b in ids]
        eng = PokerEngine(f"m_h{h:04d}", ids, d, dict(scaled), seed * 100003 + h)
        state = eng.start_hand()
        while state["type"] == "action_request":
            seat = state["seat_to_act"]
            sh = V2.Shadow(start, d)
            for e in state["action_log"]:
                if e["action"] in ("small_blind", "big_blind"):
                    continue
                sh.apply(e["seat"], e["action"], e.get("amount") or 0)
            ctx = sh.context(seat)
            board = [V2.IDX[c] for c in state["community_cards"]]
            hole = [V2.IDX[c] for c in state["your_cards"]]
            E = float(V2.equity_vs_random(board, hole)[V2.COMBO_ID[hole[0], hole[1]]])
            sit = V2.situation_features(ctx["street"], ctx["owed"], ctx["pot"], ctx["raises"],
                                        ctx["n_in"], V2.rel_position(seat, d, 2), sh.stack[seat])
            state["match_action_log"] = match_log[-200:]
            try:
                act = bots[seat](state)
            except Exception:
                act = {"action": "fold"}
            match_log.append({"hand_num": h, "seat": seat, "bot_id": ids[seat],
                              "action": act.get("action"), "amount": act.get("amount")})
            a2, m2 = sh.normalize(seat, act.get("action"), act.get("amount"))
            kind = sh.apply(seat, a2, m2)
            records.append((seat, h, sit, E, V2.action_class(kind)))
            state = eng.apply_action(seat, act)
        for b in ids:                                              # back to real chips
            chips[b] += (state["final_stacks"][b] - scaled[b]) / x
        if min(chips.values()) < 1:
            break
    return seed, records
