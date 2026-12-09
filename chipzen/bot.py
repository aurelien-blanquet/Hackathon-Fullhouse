# cython: language_level=3str
"""
poker-dl v2 on Chipzen (https://chipzen.ai).

The strategy is our FullHouse bot v2 (pokercore.py = bots/v2/bot.py: EV engine +
neural opponent model). This file is only an ADAPTER between the Chipzen SDK and
v2's world:

  Chipzen                                v2 (FullHouse format)
  ─────────────────────────────────────  ─────────────────────────────────────
  any blinds, rising over the match      chips rescaled so the big blind = 100
  fixed seats, busted seats stay         per-hand seats = players with chips
  action_history (raise = raise-to)      action_log with small/big blind entries
  round_result.action_history            match_action_log (opponent modelling)
  Action.fold/check/call/raise_to        {"action": ..., "amount": ...}

Anything unexpected falls back to a safe action instead of crashing the match.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BOT_DATA_DIR", os.path.join(_HERE, "data"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # 0.25 vCPU: threads only thrash

import pokercore as core  # noqa: E402
from chipzen import Action, Bot, GameState  # noqa: E402
from chipzen.client import run_bot  # noqa: E402

log = logging.getLogger("poker-dl")
SYNTHETIC = ("post_small_blind", "post_big_blind", "post_ante")
STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
BB_UNITS = 100                               # v2 thinks in blinds of 50/100


def reset_core():
    """Fresh opponent model for a new match (the SDK may reuse one process)."""
    core.MODEL = core.OppModel()
    core.SNAPSHOTS.clear()
    core.PROCESSED.clear()
    core.OPP_EVENTS.clear()
    core._Z_CACHE.clear()
    if hasattr(core, "TRUST"):
        core.TRUST.clear()
    core.MY_ID = None


class PokerDLBot(Bot):
    def __init__(self) -> None:
        super().__init__()
        self._reset()

    def _reset(self):
        self.my_seat = None
        self.ids = {}            # chipzen seat -> stable opponent id
        self.hands = {}          # hand_number -> {"dealer", "stacks", "live"}
        self.match_log = []      # FullHouse-style match_action_log
        self.big_blind = None
        reset_core()

    # ── lifecycle hooks (kept cheap: they run before decide) ────────────────
    def on_match_start(self, match_info: dict) -> None:
        self._reset()
        cfg = match_info.get("game_config") or {}
        self.big_blind = cfg.get("big_blind") or None
        self.my_seat = match_info.get("your_seat")
        for s in match_info.get("seats") or []:
            seat = int(s.get("seat", 0))
            self.ids[seat] = str(s.get("participant_id") or s.get("display_name") or f"seat{seat}")
            if s.get("is_self"):
                self.my_seat = seat
        log.info("match_start seat=%s config=%s", self.my_seat, cfg)

    def on_round_start(self, message: dict) -> None:
        super().on_round_start(message)
        st = message.get("state") or {}
        n = int(st.get("hand_number", 0))
        stacks = [int(x) for x in (st.get("stacks") or [])]
        dealer = int(st.get("dealer_seat", 0))
        live = sorted({s for s, x in enumerate(stacks) if x > 0} | {dealer})
        self.hands[n] = {"dealer": dealer, "stacks": stacks, "live": live}
        for old in [h for h in self.hands if h < n - 8]:
            del self.hands[old]

    def on_round_result(self, message: dict) -> None:
        super().on_round_result(message)
        try:
            res = message.get("result") or {}
            n = int(res.get("hand_number", 0))
            fr = self.hands.get(n)
            if fr is None:
                return
            hist = res.get("action_history") or []
            scale = self._scale(hist, fr)
            local = {s: i for i, s in enumerate(fr["live"])}
            for e in hist:
                a = e.get("action")
                s = e.get("seat")
                if a in SYNTHETIC or s not in local:
                    continue
                amt = e.get("amount")
                self.match_log.append({"hand_num": n, "seat": local[s], "bot_id": self._id(s), "action": a,
                                       "amount": int(round(amt * scale)) if a == "raise" and amt else None})
            del self.match_log[:-400]
        except Exception:  # bookkeeping must never kill the bot
            log.exception("round_result bookkeeping failed")

    # ── helpers ──────────────────────────────────────────────────────────────
    def _id(self, seat):
        return self.ids.get(seat, f"seat{seat}")

    def _scale(self, hist, fr):
        """Chips -> v2 units, so that this hand's big blind is worth 100."""
        bb = None
        for e in hist:
            if e.get("action") == "post_big_blind":
                posted = int(e.get("amount") or 0)
                s = e.get("seat")
                full_stack = s is not None and s < len(fr["stacks"]) and posted >= fr["stacks"][s]
                if posted > 0 and not full_stack:          # a short all-in BB is not the real blind
                    bb = posted
        if bb:
            self.big_blind = bb
        bb = bb or self.big_blind or 100
        return BB_UNITS / float(bb)

    def _build_state(self, state: GameState):
        """Chipzen GameState -> v2 state dict (or None if it cannot be rebuilt reliably)."""
        fr = self.hands.get(state.hand_number)
        if fr is None or state.your_seat not in fr["live"]:
            return None
        live = fr["live"]
        local = {s: i for i, s in enumerate(live)}
        me = local[state.your_seat]
        hist = list(state.action_history or [])
        scale = self._scale(hist, fr)
        sc = lambda x: int(round(x * scale))  # noqa: E731

        # replay the hand with the blinds/antes that were ACTUALLY posted
        start = [sc(fr["stacks"][s]) for s in live]
        sh = core.Shadow(start, local[fr["dealer"]])
        sh.stack, sh.bet, sh.pot, sh.current_bet = list(start), [0] * len(live), 0, 0
        sh.allin = [False] * len(live)
        log_fh = []
        for e in hist:
            a, s = e.get("action"), e.get("seat")
            if a not in SYNTHETIC or s not in local:
                continue
            amt = sc(e.get("amount") or 0)
            if a == "post_ante":
                take = min(amt, sh.stack[local[s]])
                sh.stack[local[s]] -= take
                sh.pot += take
            else:
                sh._put(local[s], amt)
                log_fh.append({"seat": local[s], "action": "small_blind" if a == "post_small_blind" else "big_blind",
                               "amount": amt})
        sh.current_bet = max(sh.current_bet, BB_UNITS)   # the bet to match stays a full big blind
        sh.allin = [sh.stack[i] == 0 for i in range(len(live))]
        sh.needs = {i for i in range(len(live)) if sh.active(i)}
        for e in hist:
            a, s = e.get("action"), e.get("seat")
            if a in SYNTHETIC or s not in local:
                continue
            act, amt = sh.normalize(local[s], a, sc(e.get("amount") or 0))
            log_fh.append({"seat": local[s], "action": act, "amount": amt if act in ("raise", "all_in") else None})
            sh.apply(local[s], act, amt)
        if sh.street != STREETS.get(state.phase, -1):
            log.warning("replay street %s != phase %s; using fallback", sh.street, state.phase)
            return None

        # authoritative numbers come from the server, not from the replay
        others = [s for s in range(len(state.opponent_stacks) + 1) if s != state.your_seat]
        stack_of = dict(zip(others, state.opponent_stacks))
        stack_of[state.your_seat] = state.your_stack
        my_bet = max(0, state.max_raise - state.your_stack)
        players = []
        for s in live:
            i = local[s]
            players.append({"seat": i, "bot_id": self._id(s), "stack": sc(stack_of.get(s, 0)),
                            "bet_this_street": sc(my_bet) if i == me else sh.bet[i],
                            "is_folded": bool(sh.folded[i]),
                            "is_all_in": bool(stack_of.get(s, 0) == 0 and not sh.folded[i])})
        st = {
            "type": "action_request",
            "hand_id": f"cz_h{state.hand_number:04d}",
            "seat_to_act": me,
            "players": players,
            "street": state.phase,
            "pot": sc(state.pot),
            "amount_owed": sc(state.to_call),
            "your_cards": [str(c) for c in state.hole_cards],
            "community_cards": [str(c) for c in state.board],
            "your_stack": sc(state.your_stack),
            "your_bet_this_street": sc(my_bet),
            "current_bet": sc(my_bet + state.to_call),
            "min_raise_to": sc(state.min_raise),
            "action_log": log_fh,
            "match_action_log": self.match_log[-200:],
        }
        # heads-up freezeout: chips ~ win probability, so no extra survival premium;
        # multi-way: keep v2's survival cost with a fixed horizon
        core.MATCH_HANDS = 0 if len(live) == 2 else state.hand_number + 201
        return st, scale

    @staticmethod
    def _safe(state: GameState) -> Action:
        """Emergency policy: equity vs random hands against pot odds (never crashes)."""
        valid = state.valid_actions or []
        try:
            hole = [core.IDX[str(c)] for c in state.hole_cards]
            board = [core.IDX[str(c)] for c in state.board]
            eq = float(core.equity_vs_random(board, hole)[core.COMBO_ID[hole[0], hole[1]]])
            n_opp = max(1, sum(1 for x in state.opponent_stacks if x > 0))
            eq = eq ** n_opp                                   # crude multi-way adjustment
            if "check" in valid:
                return Action.check()
            if "call" in valid and eq > state.to_call / max(1, state.pot + state.to_call):
                return Action.call()
        except Exception:
            if "check" in valid:
                return Action.check()
        return Action.fold() if "fold" in valid else Action.call()

    def _to_chipzen(self, act: dict, state: GameState, scale: float) -> Action:
        valid = state.valid_actions or []
        a = act.get("action")
        if a in ("raise", "all_in") and "raise" in valid:
            hi = state.max_raise
            lo = min(state.min_raise, hi)
            if a == "all_in":
                return Action.raise_to(hi)
            amount = int(round(float(act.get("amount") or 0) / scale))
            return Action.raise_to(max(lo, min(hi, amount)))
        if a in ("raise", "all_in", "call"):
            if "call" in valid:
                return Action.call()
            return Action.check() if "check" in valid else Action.fold()
        if a == "check":
            if "check" in valid:
                return Action.check()
            return Action.call() if "call" in valid else Action.fold()
        if "check" in valid:                       # never fold when checking is free
            return Action.check()
        return Action.fold() if "fold" in valid else Action.call()

    # ── the decision ─────────────────────────────────────────────────────────
    def decide(self, state: GameState) -> Action:
        t0 = time.perf_counter()
        how = "v2"
        try:
            built = self._build_state(state)
            if built is None:
                how, action = "fallback", self._safe(state)
            else:
                st, scale = built
                action = self._to_chipzen(core.decide(st), state, scale)
        except Exception:
            log.exception("decide failed; safe fallback")
            how, action = "error", self._safe(state)
        log.info("DECIDE hand=%s phase=%s hole=%s board=%s pot=%s to_call=%s stack=%s cz_action=%s%s via=%s "
                 "elapsed_ms=%.1f", state.hand_number, state.phase, "".join(map(str, state.hole_cards)),
                 "".join(map(str, state.board)), state.pot, state.to_call, state.your_stack, action.action,
                 f":{action.amount}" if getattr(action, "amount", None) else "", how,
                 (time.perf_counter() - t0) * 1000)
        return action


def main() -> None:
    logging.basicConfig(level=os.environ.get("BOT_LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run_bot(url, PokerDLBot(), token=os.environ.get("CHIPZEN_TOKEN"),
                        ticket=os.environ.get("CHIPZEN_TICKET") or None,
                        client_name="poker-dl", client_version="2.0.0"))


if __name__ == "__main__":
    main()
