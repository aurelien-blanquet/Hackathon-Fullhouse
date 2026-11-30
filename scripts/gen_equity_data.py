"""
Generate (features, equity) pairs for supervised training.

Training labels are deliberately NOISY (few Monte Carlo rollouts each): the
network learns the conditional mean, so many cheap noisy labels beat few exact
ones. The validation set uses many rollouts so we can measure true error.

  python scripts/gen_equity_data.py --n 1500000 --rollouts 100 --out data/equity_train.npz
  python scripts/gen_equity_data.py --n 5000 --rollouts 5000 --out data/equity_val.npz --seed 999
"""
import argparse
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokerdl.cards import encode, mc_equity, random_spot  # noqa: E402


def _chunk(args):
    seed, n, rollouts = args
    rng = random.Random(seed)
    X = np.empty((n, 113), dtype=np.uint8)  # store compactly; all features are 0/1
    y = np.empty(n, dtype=np.float32)
    for i in range(n):
        hole, board, n_opp = random_spot(rng)
        X[i] = encode(hole, board, n_opp)
        y[i] = mc_equity(hole, board, n_opp, rollouts, rng)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--rollouts", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    chunk = 10_000 if a.n >= 10_000 else a.n
    jobs = [(a.seed * 1_000_003 + k, min(chunk, a.n - k * chunk), a.rollouts)
            for k in range((a.n + chunk - 1) // chunk)]
    with Pool(a.workers) as p:
        parts = p.map(_chunk, jobs)
    X = np.concatenate([x for x, _ in parts])
    y = np.concatenate([y for _, y in parts])
    np.savez_compressed(a.out, X=X, y=y)
    print(f"saved {len(y)} samples -> {a.out}  (mean equity {y.mean():.3f})")


if __name__ == "__main__":
    main()
