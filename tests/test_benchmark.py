"""The paired benchmark must be exactly reproducible: a bot against an identical copy
of itself scores a difference of 0 on every table type (otherwise the noise of
non-replayable opponents leaks into every A/B comparison)."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.mark.parametrize("pool", ["population", "final"])
def test_identical_bots_score_identically(tmp_path, pool):
    if pool != "population" and not (ROOT / "external" / "londrwus").exists():
        pytest.skip("run tools/fetch_opponents.py first")
    import compare
    copy = tmp_path / "v0copy"
    shutil.copytree(ROOT / "bots" / "v0", copy)
    for k in range(2):
        r = compare._job((str(ROOT / "bots/v0/bot.py"), str(copy / "bot.py"), k, 60, 70_000, pool))
        assert r[0] == r[1] and r[6] == r[7]


def test_luck_correction_sums_to_zero():
    from pokerdl.sim import REFBOTS, load_bot, run_match
    bots = {f"{n}{i}": load_bot(REFBOTS[n]) for i, n in enumerate(["aggressor", "shark", "aggressor", "mathematician"])}
    r = run_match(bots, 120, seed=5, luck_adjust=True)
    assert any(abs(v) > 0 for v in r["luck"].values())          # all-ins happened
    assert abs(sum(r["luck"].values())) < 1e-6
