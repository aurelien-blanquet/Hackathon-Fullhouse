"""
Paired comparison of two bots on IDENTICAL tables.

For each match k: draw 5 opponents from the population, pick a seat and a card
seed, then play the match once with bot A in that seat and once with bot B.
Same cards, same opponents (same opponent random seeds) -> most of the luck
cancels in the difference A - B, so far fewer matches are needed.

  python scripts/compare.py bots/v1/bot.py bots/v0/bot.py --matches 100

Metric: big blinds won per 400-hand match (the competition ranks by total chips),
with a 95% confidence interval. Main column is luck-adjusted (all-in runouts
replaced by their expected value, see pokerdl/luck.py): unbiased, lower variance. A match ends early if only one bot has chips left.
"""
import argparse
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eval7  # noqa: E402
import eval7.xorshift_rand  # noqa: E402
import numpy as np  # noqa: E402

from pokerdl.pool import available, describe, sample_table  # noqa: E402
from pokerdl.population import instantiate  # noqa: E402
from pokerdl.sim import load_bot, run_match  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _play(hero_path, specs, seat, seed, hands):
    # same global RNG state for the A run and the B run: opponents that use
    # random / np.random without their own seed then behave identically
    random.seed(seed * 7 + 1)
    np.random.seed((seed * 7 + 1) % 2**32)
    eval7.xorshift_rand.seed(seed * 7 + 1)                # eval7's Monte Carlo has its own C-level RNG
    opp = [(s[0], instantiate(s, seed * 31 + i)) for i, s in enumerate(specs)]
    order = opp[:seat] + [("HERO", load_bot(hero_path))] + opp[seat:]
    res = run_match(dict(order), n_hands=hands, seed=seed, luck_adjust=True)
    raw = res["chip_delta"]["HERO"] / 100                              # big blinds won in the match
    return raw, raw + res["luck"]["HERO"] / 100, res["errors"]["HERO"]


def _job(args):
    a, b, k, hands, seed0, pool = args
    rng = random.Random(seed0 + k)
    kind = pool if pool != "mixed" else ("final" if k % 2 == 0 else "qualifier")
    specs = sample_table(rng, kind)
    seat = rng.randrange(6)
    seed = seed0 + k
    t = time.time()
    ra, la, ea = _play(a, specs, seat, seed, hands)
    ta = time.time() - t
    rb, lb, eb = _play(b, specs, seat, seed, hands)
    return ra, rb, ea, eb, ta, [s[0] for s in specs], la, lb, kind


def stats(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
    return m, 1.96 * sd / math.sqrt(len(xs))


def main():
    # Python randomizes str hashes per process, which changes set iteration order inside
    # some bots: fix it so the whole benchmark replays identically from run to run.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--matches", type=int, default=60)
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--pool", default="mixed", choices=["mixed", "final", "qualifier", "population", "heldout", "unseen"],
                    help="final = 5 strong public bots; qualifier = 2 strong + 3 synthetic; mixed = alternate")
    ap.add_argument("--out", help="save per-match results (JSON) here")
    x = ap.parse_args()
    if x.pool != "population":
        available()
    jobs = [(x.a, x.b, k, x.hands, x.seed0, x.pool) for k in range(x.matches)]
    with Pool(x.workers) as pool:
        res = pool.map(_job, jobs)
    print(f"{x.matches} paired matches x {x.hands} hands, 6-max, opponent pool: {x.pool}")
    if x.pool != "population":
        print(describe())
    print()
    print(f"  {'':12s} {'luck-adjusted':>24s}   {'raw chips':>22s}")
    for name, i_adj, i_raw in ((Path(x.a).parent.name, 6, 0), (Path(x.b).parent.name, 7, 1)):
        m, h = stats([r[i_adj] for r in res])
        mr, hr = stats([r[i_raw] for r in res])
        print(f"  {name:12s} {m:+8.1f} bb/match ± {h:6.1f}   {mr:+8.1f} bb/match ± {hr:6.1f}")
    m, h = stats([r[6] - r[7] for r in res])
    mr, hr = stats([r[0] - r[1] for r in res])
    print(f"  {'difference':12s} {m:+8.1f} bb/match ± {h:6.1f}   {mr:+8.1f} bb/match ± {hr:6.1f}")
    kinds = sorted({r[8] for r in res})
    if len(kinds) > 1:
        for kd in kinds:
            sub = [r for r in res if r[8] == kd]
            m, h = stats([r[6] - r[7] for r in sub])
            ma, _ = stats([r[6] for r in sub])
            print(f"    {kd:10s} tables (n={len(sub)}): A {ma:+7.1f} bb/match, difference {m:+7.1f} ± {h:.1f}")
    if x.out:
        import json
        json.dump([{"k": k, "table": r[8], "opponents": r[5], "a_raw": r[0], "b_raw": r[1],
                    "a_adj": r[6], "b_adj": r[7]} for k, r in enumerate(res)], open(x.out, "w"), indent=1)
    print(f"\n  errors: {sum(r[2] for r in res)} / {sum(r[3] for r in res)}   "
          f"avg time per match for A: {sum(r[4] for r in res) / len(res):.1f}s")


if __name__ == "__main__":
    main()
