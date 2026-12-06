"""
Train the equity MLP in PyTorch, then export weights to a plain .npz that the
bot runs with numpy only (PyTorch is NOT available in the competition sandbox).

  python scripts/train_equity.py --epochs 8 --out bots/v0/data/equity_net.npz

Ideas to try (each is a good DL exercise):
  * no augmentation vs suit-permutation augmentation  -> see the val error gap
  * MSE vs BCE-with-soft-labels loss
  * wider/deeper nets, LayerNorm, residual blocks
  * a permutation-invariant "DeepSets" encoder over cards instead of multi-hot
  * fewer/more rollouts per training label at a fixed compute budget
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)


class EquityNet(nn.Module):
    def __init__(self, n_in=113, hidden=(512, 256, 128)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)  # logits; equity = sigmoid(logit)


def suit_permute(x: torch.Tensor) -> torch.Tensor:
    """Apply an independent random suit relabelling to each sample.
    Equity is invariant to this, so it's free data augmentation (x24)."""
    B = x.shape[0]
    cards = x[:, :104].view(B, 2, 13, 4)
    perm = torch.argsort(torch.rand(B, 4), dim=1)            # (B,4) random permutation per row
    idx = perm.view(B, 1, 1, 4).expand(B, 2, 13, 4)
    cards = torch.gather(cards, 3, idx)
    return torch.cat([cards.reshape(B, 104), x[:, 104:]], dim=1)


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(X))
    model.train()
    err = (p - y).abs()
    return err.mean().item(), err.max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/equity_train.npz")
    ap.add_argument("--val", default="data/equity_val.npz")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--out", default="bots/v0/data/equity_net.npz")
    a = ap.parse_args()

    d = np.load(a.train)
    X, y = torch.from_numpy(d["X"].astype(np.float32)), torch.from_numpy(d["y"])
    v = np.load(a.val)
    Xv, yv = torch.from_numpy(v["X"].astype(np.float32)), torch.from_numpy(v["y"])
    print(f"train {len(y):,}  val {len(yv):,}")

    model = EquityNet()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    steps = a.epochs * (len(y) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()  # soft-label BCE: target = MC equity in [0,1]

    step = 0
    for ep in range(a.epochs):
        t0 = time.time()
        perm = torch.randperm(len(y))
        tot = 0.0
        for i in range(len(y) // a.bs):
            b = perm[i * a.bs:(i + 1) * a.bs]
            xb, yb = X[b], y[b]
            if not a.no_aug:
                xb = suit_permute(xb)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        mae, mx = evaluate(model, Xv, yv)
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / (i + 1):.4f}  "
              f"val MAE {mae:.4f}  max err {mx:.3f}  ({time.time() - t0:.0f}s)")

    # ---- export to numpy -------------------------------------------------
    weights = {}
    li = 0
    for m in model.net:
        if isinstance(m, nn.Linear):
            weights[f"W{li}"] = m.weight.detach().numpy().T.astype(np.float32)  # (in, out)
            weights[f"b{li}"] = m.bias.detach().numpy().astype(np.float32)
            li += 1
    np.savez(a.out, **weights)

    # parity check: numpy forward == torch forward
    xn = Xv[:256].numpy()
    h = xn
    for k in range(li):
        h = h @ weights[f"W{k}"] + weights[f"b{k}"]
        if k < li - 1:
            h = np.maximum(h, 0)
    pn = 1 / (1 + np.exp(-h[:, 0]))
    with torch.no_grad():
        pt = torch.sigmoid(model(Xv[:256])).numpy()
    print(f"exported {li} layers -> {a.out}; numpy/torch max diff {np.abs(pn - pt).max():.2e}")


if __name__ == "__main__":
    main()
