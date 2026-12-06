"""
Replay a population match deterministically and print v1's reasoning (EV of every
action, opponents' estimated ranges) in the hands where it lost the most.

  python scripts/trace_hand.py 50003            # finds the 3 biggest losses
  python scripts/trace_hand.py 50003 --hand 12  # one specific hand
"""
import argparse
import copy
import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pokerdl.population import instantiate, sample_opponents  # noqa: E402
from pokerdl.sim import run_match  # noqa: E402


def fresh_v1(path):
    os.environ["BOT_DATA_DIR"] = str(Path(path).parent / "data")
    spec = importlib.util.spec_from_file_location("v1trace", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def play(seed, path, targets=(), verbose=True):
    v1 = fresh_v1(path)
    rng = random.Random(seed)
    specs = sample_opponents(rng, 5, str(ROOT / "bots" / "v0" / "bot.py"))
    seat = rng.randrange(6)
    deltas = {}
    start = {}

    def hero(s):
        h = int(s["hand_id"][-4:])
        if h not in start:
            start[h] = s["your_stack"] + s["your_bet_this_street"]
        a = v1.decide(s)
        if h in targets and verbose:
            saved = (v1.RNG.getstate(), copy.deepcopy(v1.NPR.bit_generator.state))
            st = v1.build_situation(s)
            sim = v1.simulate(st["hole"], st["board"], st["opps"], 400)
            evs = v1.evaluate_actions(st, sim)
            v1.RNG.setstate(saved[0]); v1.NPR.bit_generator.state = saved[1]
            print(f'  {s["street"]:7s} {" ".join(s["your_cards"])} | {" ".join(s["community_cards"]):15s}'
                  f' pot {s["pot"]:5d} owed {s["amount_owed"]:5d} stack {s["your_stack"]:5d} -> {a}')
            print("     EV:", {f"{k[0][:5]}{k[1] or ''}": round(v) for k, v in evs.items()})
            for i, o in enumerate(st["opps"]):
                eq = v1._share(sim[0], sim[1][:, [i]], np.ones((len(sim[0]), 1), bool)).mean()
                print(f'     vs {o["id"]:12s} range {o["weights"].sum() / 1225:5.0%} of hands, our equity {eq:.2f}, '
                      f'seen {v1.MODEL.n_obs(o["id"]):.0f} actions')
        return a

    def on_end(h, alive, fs):
        if "HERO" in fs.get("final_stacks", {}) and h in start:
            deltas[h] = (fs["final_stacks"]["HERO"] - start[h]) / 100

    opp = [(sp[0], instantiate(sp, seed * 31 + i)) for i, sp in enumerate(specs)]
    order = opp[:seat] + [("HERO", hero)] + opp[seat:]
    res = run_match(dict(order), n_hands=400, seed=seed, on_hand_end=on_end)
    return res, deltas, [s[0] for s in specs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--bot", default=str(ROOT / "bots" / "v1" / "bot.py"))
    ap.add_argument("--hand", type=int)
    ap.add_argument("--worst", type=int, default=3)
    a = ap.parse_args()
    if a.hand is None:
        res, deltas, names = play(a.seed, a.bot, verbose=False)
        targets = sorted(deltas, key=deltas.get)[:a.worst]
    else:
        targets = [a.hand]
    res, deltas, names = play(a.seed, a.bot, targets=set(targets))
    print("opponents:", names, "| hero result:", res["chip_delta"]["HERO"] / 100, "bb in", res["hands"], "hands")
    print("worst hands:", {h: deltas.get(h) for h in targets})


if __name__ == "__main__":
    main()
