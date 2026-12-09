"""
Strategy profile: how often does each bot raise / limp / fold first-in preflop, by hand
strength, and how often does it continuation-bet the flop? Plays HERO on benchmark tables
and logs EVERY bot's decisions with its true hand (we see all cards in simulation), so
HERO can be compared with the strong bots in exactly the same spots.

  python scripts/strategy_profile.py bots/v2/bot.py --matches 24 --pool mixed
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BUCKETS = [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 0.50), (0.50, 1.01)]   # top x% of hands
HERO = None
POOL = "mixed"


def _pct_table():
    """Preflop strength percentile of every 2-card hand (0 = best), from v2's evaluator."""
    import os
    import importlib.util
    os.environ["BOT_DATA_DIR"] = str(ROOT / "bots" / "v2" / "data")
    spec = importlib.util.spec_from_file_location("v2ref", ROOT / "bots" / "v2" / "bot.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    s = v2.strength_all(())                                       # one value per combo
    order = np.argsort(-s)
    pct = np.empty(len(s))
    pct[order] = np.arange(len(s)) / len(s)
    return {(v2.CARDS[i], v2.CARDS[j]): float(pct[v2.COMBO_ID[i, j]]) for i, j in v2.COMBOS}


def play(k):
    import eval7.xorshift_rand
    from compare import sample_table
    from pokerdl.population import instantiate
    from pokerdl.sim import load_bot, run_match
    pct = _pct_table()
    rng = random.Random(70_000 + k)
    kind = POOL if POOL != "mixed" else ("final" if k % 2 == 0 else "qualifier")
    specs = sample_table(rng, kind)
    seat = rng.randrange(6)
    seed = 70_000 + k
    random.seed(seed)
    np.random.seed(seed)
    eval7.xorshift_rand.seed(seed)
    opp = [(s[0].rsplit("_", 1)[0], instantiate(s, seed * 31 + i)) for i, s in enumerate(specs)]
    order = opp[:seat] + [("HERO", load_bot(HERO))] + opp[seat:]
    ids = [f"{name}#{i}" for i, (name, _) in enumerate(order)]
    rows = []
    pf_aggr = {}                                                  # hand_id -> last preflop raiser
    flop_start = {}                                               # hand_id -> action_log length at the flop
    POS = {1: "SB", 2: "BTN", 3: "CO", 4: "HJ", 5: "UTG"}

    def wrap(bid, fn):
        def f(st):
            a = fn(st)
            name = bid.split("#")[0]
            act = a.get("action")
            raised = act in ("raise", "all_in")
            hid = st["hand_id"]
            log = st["action_log"]
            vol = [e for e in log if e["action"] not in ("small_blind", "big_blind")]
            c = tuple(sorted(st["your_cards"]))
            p = pct.get(c, pct.get(c[::-1]))
            if st["street"] == "preflop":
                if not any(e["action"] in ("raise", "all_in") for e in vol):
                    limpers = sum(e["action"] == "call" for e in vol)
                    n = len(st["players"])
                    bb = next(e["seat"] for e in log if e["action"] == "big_blind")
                    behind = (bb - st["seat_to_act"]) % n
                    rows.append({"bot": name, "spot": "first_in" if limpers == 0 else "limped",
                                 "pos": POS.get(behind, "EP"), "pct": p, "act": "raise" if raised else act})
                if raised:
                    pf_aggr[hid] = bid
            elif st["street"] == "flop":
                flop_start.setdefault(hid, len(log))
                bets_before = any(e["action"] in ("raise", "all_in") for e in log[flop_start[hid]:])
                if pf_aggr.get(hid) == bid and st["amount_owed"] == 0 and not bets_before:
                    rows.append({"bot": name, "spot": "cbet_chance", "pct": p, "act": "bet" if raised else "check"})
            return a
        return f

    run_match({i: wrap(i, f) for i, (_, f) in zip(ids, order)}, 400, seed)
    return rows


def init(hero, pool):
    global HERO, POOL
    HERO, POOL = hero, pool


def bucket(p):
    for lo, hi in BUCKETS:
        if lo <= p < hi:
            return f"top {int(lo * 100)}-{int(min(hi, 1) * 100)}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hero")
    ap.add_argument("--matches", type=int, default=24)
    ap.add_argument("--pool", default="mixed")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="/tmp/strategy_profile.json")
    ap.add_argument("--compare", nargs="*", default=["londrwus", "gunslinger", "advit_dcfr", "tw_dutch", "zealous"])
    a = ap.parse_args()
    with Pool(a.workers, initializer=init, initargs=(a.hero, a.pool)) as p:
        rows = [r for rs in p.map(play, range(a.matches)) for r in rs]
    json.dump(rows, open(a.out, "w"))
    for spot, acts in (("first_in", ("raise", "call", "fold")), ("cbet_chance", ("bet", "check"))):
        print(f"\n== {spot}: share of each action by hand strength (n = decisions)")
        tab = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["spot"] == spot and r["pct"] is not None and (r["bot"] == "HERO" or r["bot"] in a.compare):
                tab[r["bot"]][bucket(r["pct"])].append(r["act"])
        for bot in ["HERO"] + [b for b in a.compare if b in tab]:
            cells = []
            for lo, hi in BUCKETS:
                xs = tab[bot][bucket(lo)]
                if xs:
                    cells.append(f"{bucket(lo):>11s} " + "/".join(f"{sum(x == ac for x in xs) / len(xs):3.0%}" for ac in acts)
                                 + f" (n={len(xs)})")
            print(f"  {bot:12s} [{'/'.join(acts)}]  " + "  ".join(cells))
    print("\n== first_in raise share by position x hand strength")
    for bot in ["HERO"] + a.compare:
        line = []
        for pos in ("EP", "UTG", "HJ", "CO", "BTN", "SB"):
            xs = [r for r in rows if r["spot"] == "first_in" and r["bot"] == bot and r.get("pos") == pos]
            if not xs:
                continue
            strong = [r["act"] == "raise" for r in xs if r["pct"] < 0.30]
            weak = [r["act"] == "raise" for r in xs if r["pct"] >= 0.50]
            f = lambda v: f"{sum(v) / len(v):3.0%}" if v else "  -"
            line.append(f"{pos:>3s}: top30% {f(strong)} bottom50% {f(weak)} (n={len(xs)})")
        if line:
            print(f"  {bot:12s} " + " | ".join(line))


if __name__ == "__main__":
    main()
