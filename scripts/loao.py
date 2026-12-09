"""
Leave-one-author-out evaluation of the opponent network: how well does it predict a bot
whose author it has NEVER seen? (= the situation at the real tournament)

For each author A: train on every other author (+ the synthetic population), score on A's
bots in separate validation matches. Compare with a network trained on everyone (A
included) = the in-distribution loss. The difference is the generalization gap.

  python scripts/loao.py --epochs 20            # needs data/opp_all_{train,val}.npz
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from fetch_opponents import AUTHOR  # noqa: E402
from merge_opp_data import subset  # noqa: E402


def author_of(name):
    if name.startswith("pop_") or name == "?":
        return "population"
    if name in ("v1", "v2"):
        return "ours"
    return AUTHOR[name]


def train_and_score(train_path, vals, epochs, out, impl):
    cmd = [sys.executable, str(ROOT / "scripts" / "train_oppnet.py"), "--impl", impl, "--train", train_path,
           "--val", next(iter(vals.values())), "--epochs", str(epochs), "--out", out,
           "--extra-val"] + [f"{k}={v}" for k, v in vals.items()]
    txt = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    scores = {}
    for k in vals:
        m = re.search(rf"^\s+{re.escape(k)}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", txt, re.M)
        scores[k] = tuple(float(x) for x in m.groups())
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "opp_all_train.npz"))
    ap.add_argument("--val", default=str(ROOT / "data" / "opp_all_val.npz"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--impl", default="mine")
    ap.add_argument("--tmp", default="/tmp/loao")
    ap.add_argument("--out", default=str(ROOT / "data" / "loao_results.json"))
    a = ap.parse_args()
    tmp = Path(a.tmp)
    tmp.mkdir(exist_ok=True)
    tr, va = dict(np.load(a.train)), dict(np.load(a.val))
    auth_tr = np.array([author_of(n) for n in tr["bot_of_group"]])
    auth_va = np.array([author_of(n) for n in va["bot_of_group"]])
    authors = sorted(set(auth_va) - {"population"})
    vals = {}
    for A in authors:
        p = tmp / f"val_{A}.npz"
        np.savez(p, **subset(va, auth_va == A))
        vals[A] = str(p)
    print("validation rows per author:", {A: int((auth_va[va['group']] == A).sum()) for A in authors})

    print("training on all authors (in-distribution reference)...", flush=True)
    full = train_and_score(a.train, vals, a.epochs, str(tmp / "net_all.npz"), a.impl)
    res = {}
    for A in authors:
        print(f"training without {A}...", flush=True)
        p = tmp / f"train_wo_{A}.npz"
        np.savez(p, **subset(tr, auth_tr != A))
        held = train_and_score(str(p), {A: vals[A]}, a.epochs, str(tmp / f"net_wo_{A}.npz"), a.impl)[A]
        res[A] = {"in_distribution": full[A], "held_out": held}
        print(f"  {A:12s} in-distribution {full[A][0]:.4f}   author held out {held[0]:.4f}   "
              f"gap {held[0] - full[A][0]:+.4f}   (k=0 {held[1]:.3f}, k=96 {held[2]:.3f})", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    gaps = [r["held_out"][0] - r["in_distribution"][0] for r in res.values()]
    print(f"\nmean generalization gap: {np.mean(gaps):+.4f}  -> {a.out}")


if __name__ == "__main__":
    main()
