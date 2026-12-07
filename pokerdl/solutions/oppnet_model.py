"""
Neural opponent model: "given what this bot has done so far in the match,
what will it do now with this hand?"

  history of the opponent's past actions  ─► event MLP φ ─► mean-pool ─► style vector z
  (situation it faced + what it did;          (per action)    (DeepSets: order-free,
   never its cards)                                            any number of actions)

  [current situation, hand strength E, z] ─► head MLP ─► logits over
                                                        0 fold · 1 passive (check/call) · 2 aggressive (bet/raise)

Trained on simulated matches where we know every bot's cards. In play, v2 evaluates
the head for all 1326 possible hands of an opponent (range update), and for the hands
sampled in its Monte Carlo (will they fold to my bet?).

Run the checks:  python -m pytest tests/test_oppnet_model.py
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SIT = 15                 # situation features (bots/v2/bot.py: situation_features)
N_EVENT = N_SIT + 3        # one past action = situation + one-hot(action)
HIST = 96                  # we look at the opponent's last 96 actions
D_EVENT = 64               # size of each encoded action


class OpponentNet(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        # φ: encodes ONE past action
        self.event = nn.Sequential(nn.Linear(N_EVENT, D_EVENT), nn.ReLU(),
                                   nn.Linear(D_EVENT, D_EVENT), nn.ReLU())
        # head input: situation (15) + hand features (2) + z (64 pooled + 1 count) = 82
        self.head = nn.Sequential(nn.Linear(N_SIT + 2 + D_EVENT + 1, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 64), nn.ReLU(),
                                  nn.Linear(64, 3))

    def encode_history(self, events: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """events (B, H, N_EVENT), mask (B, H) bool (True = real action, False = padding).
        Return z (B, D_EVENT + 1): the MEAN of φ(event) over real actions only (zeros if
        there are none), concatenated with log1p(number of real actions) / 5."""
        h = self.event(events) * mask.unsqueeze(-1)
        n = mask.sum(dim=1, keepdim=True).float()
        pooled = h.sum(dim=1) / n.clamp(min=1.0)
        return torch.cat([pooled, torch.log1p(n) / 5], dim=1)

    def predict(self, sit: torch.Tensor, E: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """sit (B, N_SIT), E (B,) hand strength in [0, 1], z (B, D_EVENT + 1) style vector.
        Hand features = [E, E - pot_odds] (pot odds is sit[:, 5]): the margin by which the
        hand beats the price, which is what pot-odds bots compare.
        Feed [sit, hand features, z] to self.head. Return logits (B, 3)."""
        hand = torch.stack([E, E - sit[:, 5]], dim=1)
        return self.head(torch.cat([sit, hand, z], dim=1))

    def forward(self, sit, E, events, mask):
        return self.predict(sit, E, self.encode_history(events, mask))


def masked_cross_entropy(logits: torch.Tensor, target: torch.Tensor, facing: torch.Tensor) -> torch.Tensor:
    """Cross-entropy where FOLD (class 0) is impossible when the player is not facing a
    bet (facing == False): set that logit to a large negative number before the loss."""
    blocked = (~facing).unsqueeze(1) & (torch.arange(3, device=logits.device) == 0).unsqueeze(0)
    return F.cross_entropy(logits.masked_fill(blocked, -1e9), target)


# ── numpy side (what runs inside the competition sandbox) ───────────────────
def export_numpy(model: OpponentNet) -> dict:
    """Weights as numpy arrays, W with shape (in, out)."""
    out = {}
    for prefix, seq in (("e", model.event), ("h", model.head)):
        k = 0
        for m in seq:
            if isinstance(m, nn.Linear):
                out[f"{prefix}W{k}"] = m.weight.detach().numpy().T.astype(np.float32)
                out[f"{prefix}b{k}"] = m.bias.detach().numpy().astype(np.float32)
                k += 1
    return out


def np_encode_history(w: dict, events: np.ndarray) -> np.ndarray:
    """events (n, N_EVENT) for ONE opponent, n may be 0. Return z (D_EVENT + 1,),
    identical to OpponentNet.encode_history for a single unpadded history."""
    n = len(events)
    if n == 0:
        return np.zeros(D_EVENT + 1, dtype=np.float32)
    h = events.astype(np.float32)
    h = np.maximum(h @ w["eW0"] + w["eb0"], 0)
    h = np.maximum(h @ w["eW1"] + w["eb1"], 0)
    return np.concatenate([h.mean(axis=0), [np.log1p(n) / 5]]).astype(np.float32)


def np_action_probs(w: dict, sit: np.ndarray, E: np.ndarray, z: np.ndarray) -> np.ndarray:
    """sit (K, N_SIT), E (K,), z (D_EVENT + 1,) -> probabilities (K, 3), fold masked when not facing."""
    K = len(E)
    x = np.concatenate([sit, np.stack([E, E - sit[:, 5]], 1), np.broadcast_to(z, (K, len(z)))], 1)
    h = np.maximum(x @ w["hW0"] + w["hb0"], 0)
    h = np.maximum(h @ w["hW1"] + w["hb1"], 0)
    logits = h @ w["hW2"] + w["hb2"]
    logits[sit[:, 4] < 0.5, 0] = -1e9
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)
