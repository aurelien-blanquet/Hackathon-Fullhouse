"""
Generate the opponent-model dataset.

  python scripts/gen_opp_data.py --matches 600 --out data/opp_train.npz
  python scripts/gen_opp_data.py --matches 80  --out data/opp_val.npz --seed0 900000
  python scripts/gen_opp_data.py --real train --matches 400 --out data/opp_real_train.npz   # with real bots
  python scripts/gen_opp_data.py --real heldout --matches 60 --seed0 950000 --out data/opp_real_heldout.npz
  python scripts/gen_opp_data.py --hu --matches 3000 --out data/opp_hu_train.npz      # Chipzen format
"""
import argparse
from functools import partial
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokerdl.oppdata import gen_match, gen_match_hu, pack  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--hu", action="store_true", help="heads-up, rising blinds, to elimination (Chipzen)")
    ap.add_argument("--real", default="none", choices=["none", "train", "heldout", "all"],
                    help="real public bots at the table: train/heldout = ~half the seats from those splits; "
                         "all = 70%% of seats from all 72 bots + v1/v2 (bot names recorded per group)")
    a = ap.parse_args()
    t = time.time()
    with Pool(a.workers) as p:
        fn = gen_match_hu if a.hu else partial(gen_match, real=a.real)
        results = p.map(fn, range(a.seed0, a.seed0 + a.matches), chunksize=4)
    d = pack(results)
    np.savez_compressed(a.out, **d)
    counts = np.bincount(d["action"], minlength=3) / len(d["action"])
    print(f"{len(d['action']):,} decisions from {a.matches} matches in {time.time() - t:.0f}s -> {a.out}")
    print(f"actions: fold {counts[0]:.0%}  passive {counts[1]:.0%}  aggressive {counts[2]:.0%};"
          f"  median history length {int(np.median(d['hist_hi'] - d['hist_lo']))} actions")


if __name__ == "__main__":
    main()
