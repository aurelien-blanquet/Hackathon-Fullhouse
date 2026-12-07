"""Checks for YOUR pokerdl/oppnet_model.py against the solution.

  python -m pytest tests/test_oppnet_model.py -v

Both models get the SAME weights, so every output must match the solution's.
A test is skipped (not failed) while the function is still a TODO.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pokerdl import oppnet_model as mine  # noqa: E402
from pokerdl.solutions import oppnet_model as sol  # noqa: E402

B, H = 32, 12


def _todo(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    ref = sol.OpponentNet()
    you = mine.OpponentNet()
    you.load_state_dict(ref.state_dict())
    return ref, you


@pytest.fixture(scope="module")
def batch():
    g = torch.Generator().manual_seed(1)
    sit = torch.rand(B, sol.N_SIT, generator=g)
    sit[:, 4] = (torch.rand(B, generator=g) > 0.5).float()          # facing a bet or not
    E = torch.rand(B, generator=g)
    events = torch.rand(B, H, sol.N_EVENT, generator=g)
    lengths = torch.randint(0, H + 1, (B,), generator=g)
    lengths[0] = 0                                                   # an opponent never seen before
    mask = torch.arange(H)[None, :] < lengths[:, None]
    y = torch.randint(0, 3, (B,), generator=g)
    y[sit[:, 4] < 0.5] = torch.randint(1, 3, (int((sit[:, 4] < 0.5).sum()),), generator=g)
    return sit, E, events, mask, y


def test_encode_history(models, batch):
    ref, you = models
    sit, E, events, mask, y = batch
    z = _todo(you.encode_history, events, mask)
    assert z.shape == (B, sol.D_EVENT + 1), "z must be the pooled vector + 1 count feature"
    assert torch.allclose(z, ref.encode_history(events, mask), atol=1e-5), \
        "pooling differs: mean over REAL actions only (use the mask), zeros when there are none"
    assert torch.allclose(z[0], torch.zeros_like(z[0])), "empty history must give z = 0"


def test_padding_does_not_matter(models, batch):
    """Changing what sits in the padded positions must not change z."""
    ref, you = models
    sit, E, events, mask, y = batch
    noisy = events.clone()
    noisy[~mask] = 123.0
    z1 = _todo(you.encode_history, events, mask)
    z2 = you.encode_history(noisy, mask)
    assert torch.allclose(z1, z2, atol=1e-5), "padding leaks into z: multiply by the mask BEFORE summing"


def test_predict(models, batch):
    ref, you = models
    sit, E, events, mask, y = batch
    z = ref.encode_history(events, mask)
    out = _todo(you.predict, sit, E, z)
    assert out.shape == (B, 3)
    assert torch.allclose(out, ref.predict(sit, E, z), atol=1e-5), \
        "head input must be [sit, E, E - pot_odds, z] in that order (pot odds = sit[:, 5])"


def test_masked_cross_entropy(models, batch):
    ref, you = models
    sit, E, events, mask, y = batch
    logits = torch.randn(B, 3) * 3
    facing = sit[:, 4] > 0.5
    loss = _todo(mine.masked_cross_entropy, logits, y, facing)
    assert torch.isclose(loss, sol.masked_cross_entropy(logits, y, facing), atol=1e-5)
    # when not facing a bet, the fold logit must not matter at all
    l2 = logits.clone()
    l2[~facing, 0] += 50
    assert torch.isclose(loss, mine.masked_cross_entropy(l2, y, facing), atol=1e-5), \
        "the fold logit still matters when the player is not facing a bet"


def test_numpy_port(models, batch):
    ref, you = models
    sit, E, events, mask, y = batch
    w = sol.export_numpy(ref)
    for r in (0, 3, 7):
        ev = events[r][mask[r]].numpy()
        z = _todo(mine.np_encode_history, w, ev)
        assert np.allclose(z, sol.np_encode_history(w, ev), atol=1e-5), "numpy encode_history differs"
        p = _todo(mine.np_action_probs, w, sit[r:r + 1].numpy(), E[r:r + 1].numpy(), z)
        assert np.allclose(p, sol.np_action_probs(w, sit[r:r + 1].numpy(), E[r:r + 1].numpy(), z), atol=1e-5)
        assert np.isclose(p.sum(), 1.0)


def test_fast_training_path_matches_encode_history():
    """scripts/train_oppnet.py pools with cumulative sums; it must equal encode_history."""
    from scripts.train_oppnet import pooled_z
    torch.manual_seed(3)
    ref = sol.OpponentNet()
    ev = torch.rand(50, sol.N_EVENT)
    a = torch.tensor([0, 5, 10, 49, 20])
    b = torch.tensor([0, 25, 40, 50, 20])
    z_fast = pooled_z(ref, ev, a, b, sol.D_EVENT)
    for i in range(len(a)):
        hist = ev[a[i]:b[i]].unsqueeze(0)
        if hist.shape[1] == 0:
            hist = torch.zeros(1, 1, sol.N_EVENT)
            m = torch.zeros(1, 1, dtype=torch.bool)
        else:
            m = torch.ones(1, hist.shape[1], dtype=torch.bool)
        assert torch.allclose(z_fast[i], ref.encode_history(hist, m)[0], atol=1e-5)


def test_bot_numpy_matches_solution():
    """bots/v2/bot.py carries its own numpy copy of the network: it must agree."""
    import importlib.util
    import os
    os.environ["BOT_DATA_DIR"] = str(ROOT / "bots" / "v2" / "data")
    spec = importlib.util.spec_from_file_location("v2test", ROOT / "bots" / "v2" / "bot.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    if v2.OPPNET is None:
        pytest.skip("no trained oppnet.npz yet")
    w = v2.OPPNET
    rng = np.random.default_rng(0)
    ev = rng.random((30, sol.N_EVENT)).astype(np.float32)
    z = v2.nn_encode_history(ev)
    assert np.allclose(z, sol.np_encode_history(w, ev), atol=1e-5)
    sit = rng.random(sol.N_SIT).astype(np.float32)
    sit[4] = 1.0
    E = rng.random(10).astype(np.float32)
    assert np.allclose(v2.nn_action_probs(sit, E, z), sol.np_action_probs(w, np.tile(sit, (10, 1)), E, z), atol=1e-5)
