# Solution in training/solutions/ex2_pytorch_basics.py — try on your own first!
"""
Exercise 2 — PyTorch from zero, on a poker problem.             (~1.5 h)

Task: learn the preflop equity of all 169 starting hands vs 1-5 random
opponents with a small MLP, then export it to numpy (the competition sandbox
has numpy but NOT PyTorch). This is the real bot's equity network in miniature.

Run:  python training/ex2_pytorch_basics.py
"""
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pokerdl").is_dir())
sys.path.insert(0, str(ROOT))
from pokerdl.cards import mc_equity           # noqa: E402
from pokerdl.preflop import FEATURES, HANDS, combos  # noqa: E402

torch.manual_seed(0)
DATA = ROOT / "data" / "preflop_equity.npz"


# ── Part A: tensors and autograd ────────────────────────────────────────────
def grad_of_cube(x: float) -> float:
    """Use autograd to return d/dx (x**3) at x. (Answer should be 3x².)
    Steps: make a tensor with requires_grad=True, compute y, call y.backward(), read .grad"""
    raise NotImplementedError("TODO: grad_of_cube")


# ── Part B: data ──────────────────────────────────────────────────────────
def build_dataset():
    """X: (845, 35) = 30 hand features + one-hot(n_opp 1..5).  y: (845,) MC equity."""
    if DATA.exists():
        d = np.load(DATA)
        return d["X"], d["y"]
    print("generating preflop equity labels (one-off, ~15 s)...")
    rng = random.Random(0)
    X, y = [], []
    for i, h in enumerate(HANDS):
        for n_opp in range(1, 6):
            onehot = np.eye(5, dtype=np.float32)[n_opp - 1]
            X.append(np.concatenate([FEATURES[i], onehot]))
            y.append(mc_equity(list(combos(h)[0]), [], n_opp, 1500, rng))
    X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    DATA.parent.mkdir(exist_ok=True)
    np.savez(DATA, X=X, y=y)
    return X, y


def make_tensors(X: np.ndarray, y: np.ndarray, val_frac=0.2):
    """Shuffle, split into train/val, convert to float32 torch tensors.
    Returns Xtr, ytr, Xva, yva."""
    raise NotImplementedError("TODO: make_tensors")


# ── Part C: the model ─────────────────────────────────────────────────────
class PreflopNet(nn.Module):
    """35 -> 64 -> 64 -> 1 MLP with ReLU. forward() returns LOGITS of shape (B,)."""

    def __init__(self, n_in=35, hidden=64):
        raise NotImplementedError("TODO: PreflopNet.__init__")

    def forward(self, x):
        raise NotImplementedError("TODO: PreflopNet.forward")


# ── Part D: training ──────────────────────────────────────────────────────
def train_step(model, opt, loss_fn, xb, yb) -> float:
    """One gradient step. The 4 lines every PyTorch training loop has."""
    raise NotImplementedError("TODO: train_step")


def evaluate_mae(model, X, y) -> float:
    """Mean absolute error of sigmoid(logits) vs y, in eval mode without gradients."""
    raise NotImplementedError("TODO: evaluate_mae")


def train(epochs=400, bs=64, lr=3e-3):
    X, y = build_dataset()
    Xtr, ytr, Xva, yva = make_tensors(X, y)
    model = PreflopNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()  # target in [0,1] = "soft label"
    for ep in range(epochs):
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), bs):
            b = perm[i:i + bs]
            train_step(model, opt, loss_fn, Xtr[b], ytr[b])
        if (ep + 1) % 100 == 0:
            print(f"epoch {ep + 1:4d}  train MAE {evaluate_mae(model, Xtr, ytr):.4f}"
                  f"  val MAE {evaluate_mae(model, Xva, yva):.4f}")
    return model, Xva, yva


# ── Part E: export to numpy ───────────────────────────────────────────────
def export_numpy(model) -> dict:
    """Return {"W0","b0","W1","b1",...} as numpy arrays with W of shape (in, out)
    (nn.Linear stores weight as (out, in), so transpose)."""
    raise NotImplementedError("TODO: export_numpy")


def numpy_forward(weights: dict, x: np.ndarray) -> np.ndarray:
    """Pure-numpy forward pass returning probabilities (sigmoid of the last layer)."""
    raise NotImplementedError("TODO: numpy_forward")


# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    g = grad_of_cube(2.0)
    print(f"[A] d/dx x^3 at 2 = {g}  ->", "PASS" if abs(g - 12) < 1e-6 else "FAIL")

    model, Xva, yva = train()
    mae = evaluate_mae(model, Xva, yva)
    print(f"[D] final val MAE {mae:.4f} ->", "PASS" if mae < 0.02 else "FAIL (target < 0.02)")

    W = export_numpy(model)
    with torch.no_grad():
        pt = torch.sigmoid(model(Xva)).numpy()
    diff = np.abs(numpy_forward(W, Xva.numpy()) - pt).max()
    print(f"[E] numpy vs torch max diff {diff:.2e} ->", "PASS" if diff < 1e-5 else "FAIL")

    # Look at what the network learned: best and worst hands heads-up
    one = np.concatenate([FEATURES, np.tile(np.eye(5, dtype=np.float32)[0], (169, 1))], axis=1)
    eq = numpy_forward(W, one)
    order = np.argsort(-eq)
    print("\nheads-up equity (model):",
          "  best:", ", ".join(f"{HANDS[i]} {eq[i]:.2f}" for i in order[:5]),
          "  worst:", ", ".join(f"{HANDS[i]} {eq[i]:.2f}" for i in order[-3:]))
