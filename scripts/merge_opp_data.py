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
        ng = int(d["group"].max()) + 1
        names = d["bot_of_group"] if "bot_of_group" in d.files else np.full(ng, "?", dtype="<U40")
        out.setdefault("bot_of_group", []).append(names.astype("<U40"))
        rows += len(d["action"])
        groups += ng
    return {k: np.concatenate(v) for k, v in out.items()}


def subset(d, keep_group):
    """Keep only whole groups (keep_group: bool per group id); re-index rows and histories."""
    keep = keep_group[d["group"]]
    idx = np.nonzero(keep)[0]
    new_row = np.cumsum(keep) - 1                       # old row -> new row index (for kept rows)
    out = {k: d[k][idx] for k in ("sit", "E", "action", "hand")}
    out["hist_lo"] = new_row[d["hist_lo"][idx]]
    # hist_hi = first row of the current hand in the same group: that row is kept too
    out["hist_hi"] = new_row[d["hist_hi"][idx]]
    gid = np.unique(d["group"][idx], return_inverse=True)[1]
    out["group"] = gid
    if "bot_of_group" in d:
        out["bot_of_group"] = np.asarray(d["bot_of_group"])[np.nonzero(keep_group)[0]]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = merge(a.inputs)
    np.savez_compressed(a.out, **m)
    print(f"{len(m['action']):,} rows, {int(m['group'].max()) + 1} opponent histories -> {a.out}")
