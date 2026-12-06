"""
Benchmark a bot at 6-max tables against a field of opponents.

  python scripts/evaluate.py bots/v0/bot.py --field shark aggressor mathematician template ref_bot_2 --matches 200

Reports win rate in bb/100 (big blinds won per 100 hands) with a 95% CI.
The hero's seat is rotated every match; the field is shuffled.
"""
import argparse
import math
import random
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokerdl.sim import REFBOTS, load_bot, run_match  # noqa: E402

BB = 100


def _one(args):
    hero_path, field_paths, seed, hands = args
    rng = random.Random(seed)
    opp = list(field_paths)
    rng.shuffle(opp)
    seat = seed % (len(opp) + 1)
    order = opp[:seat] + [("HERO", hero_path)] + opp[seat:]
    bots = {bid: load_bot(p) for bid, p in order}
    res = run_match(bots, n_hands=hands, seed=seed)
    return res["chip_delta"], res["hands"], res["errors"]["HERO"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hero")
    ap.add_argument("--field", nargs="+", default=["shark", "aggressor", "mathematician", "template", "ref_bot_2"],
                    help="refbot names or paths to bot.py files")
    ap.add_argument("--matches", type=int, default=100)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=10_000)
    a = ap.parse_args()

    field = []
    for i, f in enumerate(a.field):
        path = REFBOTS.get(f, f)
        field.append((f"{Path(f).stem}_{i}", path))

    jobs = [(a.hero, field, a.seed0 + k, a.hands) for k in range(a.matches)]
    with Pool(a.workers) as pool:
        results = pool.map(_one, jobs)

    per_bot = {}
    errs = 0
    for deltas, hands, e in results:
        errs += e
        for bid, d in deltas.items():
            per_bot.setdefault(bid, []).append(d / BB / hands * 100)  # bb/100
    print(f"{a.matches} matches x {a.hands} hands, 6-max\n")
    print(f"{'bot':22s} {'bb/100':>9s} {'±95%':>8s}")
    for bid, xs in sorted(per_bot.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
        print(f"{bid:22s} {m:9.1f} {1.96 * sd / math.sqrt(len(xs)):8.1f}")
    if errs:
        print(f"\nHERO errors (auto-folds from exceptions): {errs}")


if __name__ == "__main__":
    main()
