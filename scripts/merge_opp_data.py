"""
Concatenate opponent datasets (e.g. 6-max + heads-up) into one training file.
Row indices (hist_lo/hist_hi) and group ids are shifted so histories stay intact.

  python scripts/merge_opp_data.py data/opp_train.npz data/opp_hu_train.npz --out data/opp_mix_train.npz
"""
import argparse

import numpy as np


def merge(paths):
    out = {k: [] for k in ("sit", "E", "action", "group", "hand", "hist_lo", "hist_hi")}
    rows = groups = 0
    for p in paths:
        d = np.load(p)
        for k in ("sit", "E", "action", "hand"):
            out[k].append(d[k])
        out["group"].append(d["group"] + groups)
        out["hist_lo"].append(d["hist_lo"] + rows)
        out["hist_hi"].append(d["hist_hi"] + rows)
        rows += len(d["action"])
        groups += int(d["group"].max()) + 1
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = merge(a.inputs)
    np.savez_compressed(a.out, **m)
    print(f"{len(m['action']):,} rows, {int(m['group'].max()) + 1} opponent histories -> {a.out}")
