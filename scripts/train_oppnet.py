"""
Train the neural opponent model, evaluate how fast it "reads" a new opponent,
and export it to numpy for bot v2.

  python scripts/train_oppnet.py                    # uses YOUR pokerdl/oppnet_model.py
  python scripts/train_oppnet.py --impl solution    # uses pokerdl/solutions/oppnet_model.py

Key output: validation loss as a function of how many past actions of the opponent the
network is allowed to see (0, 5, 20, 96). If it drops as history grows, the network is
learning each bot's algorithm *in context*, during the match, without any gradient step.
"""
import argparse
import importlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


def load_impl(name):
    mod = importlib.import_module("pokerdl.solutions.oppnet_model" if name == "solution" else "pokerdl.oppnet_model")
    return mod


class Data:
    """Holds one dataset; builds batches of (situation, E, history events, mask, action)."""

    def __init__(self, path, impl):
        if isinstance(path, (list, tuple)):          # several files: concatenate (history indices shifted)
            sys.path.insert(0, str(ROOT / "scripts"))
            from merge_opp_data import merge
            d = merge(path) if len(path) > 1 else np.load(path[0])
        else:
            d = np.load(path)
        self.sit = torch.from_numpy(d["sit"])
        self.E = torch.from_numpy(d["E"])
        self.y = torch.from_numpy(d["action"])
        self.lo = d["hist_lo"]
        self.hi = d["hist_hi"]
        onehot = np.eye(3, dtype=np.float32)[d["action"]]
        self.events = np.concatenate([d["sit"], onehot], axis=1)       # every row is also someone's history event
        self.H = impl.HIST
        self.n = len(self.y)

    def batch(self, idx, max_hist=None, truncate_prob=0.0, rng=None):
        H = self.H
        lo, hi = self.lo[idx], self.hi[idx]
        avail = np.minimum(hi - lo, H if max_hist is None else min(H, max_hist))
        if truncate_prob > 0:
            # history dropout: often pretend we have seen fewer actions, so the model
            # also works at the start of a match (most rows come from late in matches)
            cut = rng.random(len(idx)) < truncate_prob
            avail = np.where(cut, (rng.random(len(idx)) * (avail + 1)).astype(np.int64), avail)
        pos = hi[:, None] - H + np.arange(H)[None, :]                    # last H rows before hi
        mask = pos >= (hi - avail)[:, None]
        ev = self.events[np.clip(pos, 0, self.n - 1)] * mask[..., None]
        return (self.sit[idx], self.E[idx], torch.from_numpy(ev), torch.from_numpy(mask), self.y[idx])


class GroupBatcher:
    """Fast training batches: take whole (match, bot) groups. Their rows are both the
    decisions to predict AND each other's history, so each action is encoded by φ once,
    and every row's style vector z = mean of φ over its window, via cumulative sums.
    Gives exactly the same z as model.encode_history (checked in tests)."""

    def __init__(self, data):
        self.d = data
        starts = np.nonzero(np.r_[True, data.lo[1:] != data.lo[:-1]])[0]
        self.starts = starts
        self.ends = np.r_[starts[1:], data.n]
        self.ev_t = torch.from_numpy(data.events)

    def batches(self, rng, rows_per_batch=2048, truncate_prob=0.5):
        order = rng.permutation(len(self.starts))
        cur = []
        size = 0
        for gi in order:
            cur.append(gi)
            size += self.ends[gi] - self.starts[gi]
            if size >= rows_per_batch:
                yield self._make(cur, rng, truncate_prob)
                cur, size = [], 0
        if cur:
            yield self._make(cur, rng, truncate_prob)

    def _make(self, groups, rng, truncate_prob):
        d = self.d
        rows = np.concatenate([np.arange(self.starts[g], self.ends[g]) for g in groups])
        local = np.empty(len(rows), dtype=np.int64)      # position of each row in the batch's event list
        local[:] = np.arange(len(rows))
        offset = {}
        p = 0
        for g in groups:
            offset[g] = p
            p += self.ends[g] - self.starts[g]
        base = np.concatenate([np.full(self.ends[g] - self.starts[g], offset[g] - self.starts[g]) for g in groups])
        hi = d.hi[rows] + base                            # window end (exclusive), batch-local
        lo = d.lo[rows] + base
        avail = np.minimum(hi - lo, d.H)
        cut = rng.random(len(rows)) < truncate_prob
        avail = np.where(cut, (rng.random(len(rows)) * (avail + 1)).astype(np.int64), avail)
        return rows, torch.from_numpy(hi - avail), torch.from_numpy(hi), self.ev_t[rows]


def pooled_z(model, ev, a, b, d_event):
    """z for windows [a, b) of the batch's events: mean of φ + log1p(count)/5."""
    h = model.event(ev)
    c = torch.cat([torch.zeros(1, h.shape[1]), torch.cumsum(h, 0)], 0)
    n = (b - a).float().unsqueeze(1)
    pooled = (c[b] - c[a]) / n.clamp(min=1.0)
    return torch.cat([pooled, torch.log1p(n) / 5], 1)


def evaluate(model, impl, data, rows, max_hist=None):
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), 2048):
            sit, E, ev, mask, y = data.batch(rows[i:i + 2048], max_hist=max_hist)
            loss = impl.masked_cross_entropy(model(sit, E, ev, mask), y, sit[:, 4] > 0.5)
            tot += loss.item() * len(y)
            cnt += len(y)
    model.train()
    return tot / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="mine", choices=["mine", "solution"])
    ap.add_argument("--train", nargs="+", default=[str(ROOT / "data" / "opp_train.npz")],
                    help="one or more datasets, concatenated")
    ap.add_argument("--val", default=str(ROOT / "data" / "opp_val.npz"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=2048, help="rows per batch (whole opponent histories)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=str(ROOT / "bots" / "v2" / "data" / "oppnet.npz"))
    ap.add_argument("--extra-val", nargs="*", default=[], help="name=path.npz, scored after training")
    a = ap.parse_args()

    impl = load_impl(a.impl)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tr, va = Data(a.train, impl), Data(a.val, impl)
    print(f"train {tr.n:,} decisions, val {va.n:,}")
    try:
        model = impl.OpponentNet()
        model(*tr.batch(np.arange(4))[:4])
    except NotImplementedError as e:
        sys.exit(f"Fill in the TODOs in pokerdl/oppnet_model.py first ({e}), or run with --impl solution")

    # baseline: always predict the overall action frequencies (separately facing / not facing)
    fac_tr = (tr.sit[:, 4] > 0.5).numpy()
    fac_va = (va.sit[:, 4] > 0.5).numpy()
    base = 0.0
    for f in (True, False):
        p = np.bincount(tr.y.numpy()[fac_tr == f], minlength=3) + 1.0
        p = p / p.sum()
        base += -np.log(p[va.y.numpy()[fac_va == f]]).sum()
    print(f"baseline (action frequencies only): val loss {base / va.n:.4f}")

    rows_va = np.random.default_rng(1).choice(va.n, size=min(va.n, 60000), replace=False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (tr.n // a.bs + len(np.unique(tr.lo)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    gb = GroupBatcher(tr)
    for ep in range(a.epochs):
        t0 = time.time()
        run, nb = 0.0, 0
        for rows, wa, wb, ev in gb.batches(rng, rows_per_batch=a.bs):
            z = pooled_z(model, ev, wa, wb, impl.D_EVENT)
            sit = tr.sit[rows]
            loss = impl.masked_cross_entropy(model.predict(sit, tr.E[rows], z), tr.y[rows], sit[:, 4] > 0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched.last_epoch + 1 < sched.total_steps:
                sched.step()
            run += loss.item()
            nb += 1
        print(f"epoch {ep + 1}/{a.epochs}  train loss {run / nb:.4f}  "
              f"val loss {evaluate(model, impl, va, rows_va):.4f}  ({time.time() - t0:.0f}s)")

    # ── does it learn opponents in context? loss vs number of past actions seen ──
    long_rows = np.nonzero(va.hi - va.lo >= impl.HIST)[0]
    long_rows = np.random.default_rng(2).choice(long_rows, size=min(len(long_rows), 30000), replace=False)
    print("\nval loss on the same decisions, giving the model only the last k actions of the opponent:")
    for k in (0, 5, 20, 50, impl.HIST):
        print(f"  k = {k:3d}   loss {evaluate(model, impl, va, long_rows, max_hist=k):.4f}")

    w = impl.export_numpy(model)
    np.savez(a.out, **w)
    if a.extra_val:
        sys.path.insert(0, str(ROOT / "scripts"))
        from eval_oppnet import loss as np_loss
        print("\nexported model on other datasets (all rows / k=0 / k=96):")
        for item in a.extra_val:
            name, path = item.split("=", 1)
            print(f"  {name:12s} {np_loss(w, path):.4f}  {np_loss(w, path, max_hist=0, long_only=True):.3f}"
                  f"  {np_loss(w, path, long_only=True):.3f}")
    # parity check numpy vs torch on a few rows
    sit, E, ev, mask, y = va.batch(np.arange(64))
    with torch.no_grad():
        logits = model(sit, E, ev, mask)
        logits = logits.masked_fill((sit[:, 4] <= 0.5).unsqueeze(1) & (torch.arange(3) == 0).unsqueeze(0), -1e9)
        pt = torch.softmax(logits, 1).numpy()
    diffs = []
    for r in range(64):
        z = impl.np_encode_history(w, ev[r][mask[r]].numpy())
        pn = impl.np_action_probs(w, sit[r:r + 1].numpy(), E[r:r + 1].numpy(), z)
        diffs.append(np.abs(pn - pt[r:r + 1]).max())
    print(f"\nexported -> {a.out}; numpy vs torch max diff {max(diffs):.1e}")


if __name__ == "__main__":
    main()
