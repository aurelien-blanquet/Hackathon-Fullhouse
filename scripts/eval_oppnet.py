"""
Score an EXPORTED opponent network (the .npz the bot loads) on any opponent datasets,
with the bot's own numpy code path. Lower loss = better predictions of what bots do.

  python scripts/eval_oppnet.py bots/v2/data/oppnet.npz \
      population=data/opp_val.npz real=data/opp_real_val.npz heldout=data/opp_real_heldout.npz

Reports cross-entropy (masked like training: no fold option when not facing a bet)
overall and by how many past actions of the opponent the network was shown.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pokerdl.solutions.oppnet_model import HIST  # noqa: E402


def probs(w, sit, E, ev, mask):
    """Batched copy of np_encode_history + np_action_probs."""
    h = np.maximum(ev @ w["eW0"] + w["eb0"], 0)
    h = np.maximum(h @ w["eW1"] + w["eb1"], 0)
    n = mask.sum(1, keepdims=True)
    pooled = (h * mask[..., None]).sum(1) / np.maximum(n, 1)
    z = np.concatenate([pooled, np.log1p(n) / 5], 1)
    x = np.concatenate([sit, np.stack([E, E - sit[:, 5]], 1), z], 1)
    h = np.maximum(x @ w["hW0"] + w["hb0"], 0)
    h = np.maximum(h @ w["hW1"] + w["hb1"], 0)
    logits = h @ w["hW2"] + w["hb2"]
    logits[sit[:, 4] < 0.5, 0] = -1e9
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def loss(w, path, n_rows=30000, max_hist=None, long_only=False, seed=0):
    d = np.load(path)
    sit, E, y, lo, hi = d["sit"], d["E"], d["action"], d["hist_lo"], d["hist_hi"]
    events = np.concatenate([sit, np.eye(3, dtype=np.float32)[y]], 1)
    rows = np.nonzero(hi - lo >= HIST)[0] if long_only else np.arange(len(y))
    rows = np.random.default_rng(seed).choice(rows, size=min(len(rows), n_rows), replace=False)
    tot = 0.0
    for i in range(0, len(rows), 2048):
        r = rows[i:i + 2048]
        avail = np.minimum(hi[r] - lo[r], HIST if max_hist is None else min(HIST, max_hist))
        pos = hi[r][:, None] - HIST + np.arange(HIST)[None, :]
        mask = pos >= (hi[r] - avail)[:, None]
        ev = events[np.clip(pos, 0, len(y) - 1)] * mask[..., None]
        p = probs(w, sit[r], E[r], ev, mask.astype(np.float32))
        tot += -np.log(np.maximum(p[np.arange(len(r)), y[r]], 1e-9)).sum()
    return tot / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("datasets", nargs="+", help="name=path.npz")
    a = ap.parse_args()
    w = dict(np.load(a.weights))
    print(f"{a.weights}")
    print(f"  {'dataset':12s} {'all rows':>9s}   " + "  ".join(f"k={k:<3d}" for k in (0, 20, HIST)))
    for item in a.datasets:
        name, path = item.split("=", 1)
        by_k = [loss(w, path, max_hist=k, long_only=True) for k in (0, 20, HIST)]
        print(f"  {name:12s} {loss(w, path):9.4f}   " + "  ".join(f"{v:.3f}" for v in by_k))


if __name__ == "__main__":
    main()
