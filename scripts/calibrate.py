"""
Is v1's model of the world right? For every bet/raise v1 makes, compare what the
model PREDICTED (probability everyone folds, EV) with what actually HAPPENED.
Grouped by bet size relative to the pot. Overconfident buckets = bugs to fix.

  python scripts/calibrate.py --matches 60
"""
import argparse
import copy
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pokerdl.population import instantiate, sample_opponents  # noqa: E402
from pokerdl.sim import run_match  # noqa: E402
from scripts.trace_hand import fresh_v1  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=60)
    ap.add_argument("--bot", default=str(ROOT / "bots" / "v1" / "bot.py"))
    a = ap.parse_args()
    rows = []
    for k in range(a.matches):
        seed = 60_000 + k
        v1 = fresh_v1(a.bot)
        rng = random.Random(seed)
        specs = sample_opponents(rng, 5, str(ROOT / "bots" / "v0" / "bot.py"))
        seat = rng.randrange(6)
        pending = {}

        def hero(s):
            act = v1.decide(s)
            if act["action"] in ("raise", "all_in") and s["street"] != "preflop":
                saved = (v1.RNG.getstate(), copy.deepcopy(v1.NPR.bit_generator.state))
                st = v1.build_situation(s)
                sim = v1.simulate(st["hole"], st["board"], st["opps"], 400)
                evs = v1.evaluate_actions(st, sim)
                v1.RNG.setstate(saved[0]); v1.NPR.bit_generator.state = saved[1]
                T = act.get("amount") or (s["your_stack"] + s["your_bet_this_street"])
                key = next((kk for kk in evs if kk[0] in ("raise", "all_in") and kk[1] == T), None)
                if key is None:
                    key = max((kk for kk in evs if kk[0] in ("raise", "all_in")), key=lambda kk: kk[1])
                p_fold = v1.FOLD_PRED.get(key[1], float("nan"))
                frac = (T - s["your_bet_this_street"]) / max(1, s["pot"])
                pending[s["hand_id"]] = dict(frac=frac, ev=evs[key], p_fold=p_fold, n_act=len(s["action_log"]),
                                             chips_before=s["your_stack"] + 0, street=s["street"], seat=s["seat_to_act"])
            return act

        def on_end(h, alive, fs):
            hid = f"m_h{h:04d}"
            if hid not in pending or "HERO" not in fs.get("final_stacks", {}):
                return
            p = pending.pop(hid)
            later = fs["action_log"][p["n_act"]:]
            # did everyone fold to our bet? (no opponent call/raise after our action)
            responses = [e for e in later[1:] if e["seat"] != p["seat"]]
            all_folded = bool(responses) and all(e["action"] == "fold" for e in responses)
            result = fs["final_stacks"]["HERO"] - p["chips_before"]
            rows.append((p["frac"], p["p_fold"], all_folded, p["ev"], result))

        opp = [(sp[0], instantiate(sp, seed * 31 + i)) for i, sp in enumerate(specs)]
        order = opp[:seat] + [("HERO", hero)] + opp[seat:]
        run_match(dict(order), n_hands=400, seed=seed, on_hand_end=on_end)

    buckets = [(0, 0.6, "< 60% pot"), (0.6, 1.2, "60-120% pot"), (1.2, 3, "1.2-3x pot"), (3, 1e9, "> 3x pot (overbet shove)")]
    print(f"{len(rows)} postflop bets/raises by v1\n")
    print(f"{'bet size':26s} {'n':>5s} {'pred P(fold)':>13s} {'actual':>7s} {'pred EV':>9s} {'actual':>9s}  (bb)")
    for lo, hi, name in buckets:
        r = [x for x in rows if lo <= x[0] < hi]
        if not r:
            continue
        pf = np.nanmean([x[1] for x in r]); af = np.mean([x[2] for x in r])
        pe = np.mean([x[3] for x in r]) / 100; ae = np.mean([x[4] for x in r]) / 100
        se = np.std([x[4] for x in r]) / 100 / np.sqrt(len(r))
        print(f"{name:26s} {len(r):5d} {pf:13.0%} {af:7.0%} {pe:+9.1f} {ae:+9.1f} ± {1.96 * se:.1f}")


if __name__ == "__main__":
    main()
