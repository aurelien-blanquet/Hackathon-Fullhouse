"""
All-in luck adjustment for benchmarking (a simple relative of AIVAT).

When every player still in the hand is all-in (or all but one), the rest of the
board is dealt with no more decisions: who wins is pure luck. LuckEngine records,
at that moment, each player's EXPECTED share of the pot over all possible runouts
(exact for 1-2 cards to come, Monte Carlo for a preflop all-in), then lets the
engine deal the real cards as usual.

    luck[b] = expected payout - actual payout

Adding `luck` to a bot's chip result removes the runout luck. Its expectation is
zero, so the adjusted result is still an unbiased estimate of skill, with far less
variance: the big coin-flip swings disappear.
"""
from __future__ import annotations

import itertools
import random
import zlib

import eval7

from engine_game import PokerEngine

MC_RUNOUTS = 600          # samples for preflop all-ins (5 cards to come)


class LuckEngine(PokerEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.luck = {}

    def _expected_payout(self):
        contenders = [p for p in self.players if not p.is_folded]
        pots = self._compute_side_pots()
        need = 5 - len(self.community_cards)
        rest = self._deck_cards[self._deck_idx:]
        if need <= 2:
            runouts = list(itertools.combinations(rest, need))
        else:
            rng = random.Random(zlib.crc32(f"{self.seed}:{self.hand_id}".encode()))   # stable across processes
            runouts = [rng.sample(rest, need) for _ in range(MC_RUNOUTS)]
        exp = {p.bot_id: 0.0 for p in self.players}
        board0 = list(self.community_cards)
        for extra in runouts:
            board = board0 + list(extra)
            score = {p.bot_id: eval7.evaluate(p.hole_cards + board) for p in contenders}
            for pot in pots:
                elig = [p.bot_id for p in pot["eligible"]]
                best = max(score[b] for b in elig)
                win = [b for b in elig if score[b] == best]
                for b in win:
                    exp[b] += pot["amount"] / len(win)
        return {b: v / len(runouts) for b, v in exp.items()}

    def _run_it_out(self):
        contenders = [p for p in self.players if not p.is_folded]
        if len(contenders) < 2 or len(self.community_cards) >= 5:
            return super()._run_it_out()
        exp = self._expected_payout()
        before = {p.bot_id: p.stack for p in self.players}
        result = super()._run_it_out()
        self.luck = {p.bot_id: exp[p.bot_id] - (p.stack - before[p.bot_id]) for p in self.players}
        return result
