"""
Paired comparison of two bots on IDENTICAL tables.

For each match k: draw 5 opponents from the population, pick a seat and a card
seed, then play the match once with bot A in that seat and once with bot B.
Same cards, same opponents (same opponent random seeds) -> most of the luck
cancels in the difference A - B, so far fewer matches are needed.

  python scripts/compare.py bots/v1/bot.py bots/v0/bot.py --matches 100

Metric: big blinds won per 400-hand match (the competition ranks by total chips),
with a 95% confidence interval. A match ends early if only one bot has chips left.
"""
import argparse
import math
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokerdl.population import instantiate, sample_opponents  # noqa: E402
from pokerdl.sim import load_bot, run_match  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _play(hero_path, specs, seat, seed, hands):
    opp = [(s[0], instantiate(s, seed * 31 + i)) for i, s in enumerate(specs)]
    order = opp[:seat] + [("HERO", load_bot(hero_path))] + opp[seat:]
    res = run_match(dict(order), n_hands=hands, seed=seed)
    return res["chip_delta"]["HERO"] / 100, res["errors"]["HERO"]     # big blinds won in the match


def _job(args):
    a, b, k, hands, seed0 = args
    rng = random.Random(seed0 + k)
    specs = sample_opponents(rng, 5, str(ROOT / "bots" / "v0" / "bot.py"))
    seat = rng.randrange(6)
    seed = seed0 + k
    t = time.time()
    ra, ea = _play(a, specs, seat, seed, hands)
    ta = time.time() - t
    rb, eb = _play(b, specs, seat, seed, hands)
    return ra, rb, ea, eb, ta, [s[0] for s in specs]


def stats(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
    return m, 1.96 * sd / math.sqrt(len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--matches", type=int, default=60)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=50_000)
    x = ap.parse_args()
    jobs = [(x.a, x.b, k, x.hands, x.seed0) for k in range(x.matches)]
    with Pool(x.workers) as pool:
        res = pool.map(_job, jobs)
    A = [r[0] for r in res]
    B = [r[1] for r in res]
    D = [r[0] - r[1] for r in res]
    print(f"{x.matches} paired matches x {x.hands} hands, 6-max, opponents from pokerdl/population.py\n")
    for name, xs in ((Path(x.a).parent.name, A), (Path(x.b).parent.name, B), ("difference", D)):
        m, h = stats(xs)
        print(f"  {name:12s} {m:+8.1f} bb per match  ± {h:.1f}")
    print(f"\n  errors: {sum(r[2] for r in res)} / {sum(r[3] for r in res)}   "
          f"avg time per match for A: {sum(r[4] for r in res) / len(res):.1f}s")


if __name__ == "__main__":
    main()
