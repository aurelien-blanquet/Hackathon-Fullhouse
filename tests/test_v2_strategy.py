"""Strategy regressions for bot v2."""
import importlib.util
import os
import sys
from pathlib import Path

import eval7

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pokerdl.sim import PokerEngine  # noqa: E402


def _v2():
    os.environ["BOT_DATA_DIR"] = str(ROOT / "bots" / "v2" / "data")
    spec = importlib.util.spec_from_file_location("v2_strategy_test", ROOT / "bots" / "v2" / "bot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Fixed(PokerEngine):
    deck = None

    def _build_deck(self):
        rest = [eval7.Card(r + s) for r in "23456789TJQKA" for s in "shdc" if r + s not in self.deck]
        self._deck_cards = [eval7.Card(c) for c in self.deck] + rest
        self._deck_idx = 0


def _utg_evs(v2, c1, c2):
    ids = ["P0", "P1", "P2", "HERO", "P4", "P5"]           # dealer 0: SB 1, BB 2, UTG = seat 3
    eng = _Fixed("m_h0001", ids, 0, {b: 10000 for b in ids}, 1)
    eng.deck = ["7c", "2d", "8h", "3s", "9c", "4d", c1, c2, "Tc", "5d", "Jh", "6s"]
    st = eng.start_hand()
    st["match_action_log"] = []
    v2.decide(dict(st))
    S = v2.build_situation(dict(st))
    return v2.evaluate_actions(S, v2.simulate(S["hole"], S["board"], S["opps"], 2000))


def test_open_raising_premium_hand_utg_beats_limping():
    """A raise to 2.5-4bb that can only be re-raised to ~3x cannot bust a 100bb stack:
    no 'cost of busting' may be charged (bug: it was, making AA/KK/AK limp)."""
    v2 = _v2()
    for c1, c2 in (("As", "Ad"), ("Ks", "Kd"), ("As", "Kd")):
        evs = _utg_evs(v2, c1, c2)
        best_raise = max(x for (a, _), x in evs.items() if a == "raise")
        assert best_raise > evs[("call", 0)], (c1, c2, evs)
        assert best_raise > -400, (c1, c2, best_raise)
