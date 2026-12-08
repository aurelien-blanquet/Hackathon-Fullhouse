"""The pure-Python evaluator (used on Chipzen, where eval7 is not allowed) must
handle every river board, and agree with eval7 on the ordering of real hands."""
import os, random, sys, importlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent


def load_core(hide_eval7):
    os.environ["BOT_DATA_DIR"] = str(ROOT / "bots/v2/data")
    saved = sys.modules.get("eval7")
    if hide_eval7:
        sys.modules["eval7"] = None
    sys.path.insert(0, str(ROOT / "bots/v2"))
    sys.modules.pop("bot", None)
    try:
        return importlib.import_module("bot")
    finally:
        sys.path.pop(0)
        sys.modules.pop("bot", None)
        if hide_eval7:
            if saved is None: sys.modules.pop("eval7", None)
            else: sys.modules["eval7"] = saved


def test_strength_all_quads_board_without_eval7():
    b = load_core(True)
    board = tuple(b.CARDS.index(c) for c in ["2c", "2h", "5c", "2d", "2s"])
    s = b.strength_all(board)                       # used to raise IndexError
    assert s.shape == (b.N_COMBOS,) and np.isfinite(s).all()


def test_python_evaluator_matches_eval7_ordering():
    py, e7 = load_core(True), load_core(False)
    rng = random.Random(1)
    for _ in range(150):
        board = tuple(rng.sample(range(52), 5))
        a, c = py.strength_all(board), e7.strength_all(board)
        ok = a >= 0
        assert ((a < 0) == (c < 0)).all()
        ra = np.argsort(np.argsort(a[ok], kind="stable"), kind="stable")
        # same ranking up to ties: compare via pairwise sign on a sample
        idx = np.array(rng.sample(range(ok.sum()), 200))
        da = np.sign(a[ok][idx][:, None] - a[ok][idx][None, :])
        dc = np.sign(c[ok][idx][:, None] - c[ok][idx][None, :])
        assert (da == dc).all()
