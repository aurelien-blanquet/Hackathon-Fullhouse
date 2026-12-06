"""The shadow table must reproduce the engine's betting state exactly.

Bots here act randomly, including INVALID actions (check facing a bet, tiny
raises, raises bigger than the stack, garbage), because the official runner
logs the raw action and the engine silently corrects it.
"""
import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pokerdl.sim import run_match  # noqa: E402


def _load_v1():
    import os
    os.environ["BOT_DATA_DIR"] = str(ROOT / "bots" / "v1" / "data")
    spec = importlib.util.spec_from_file_location("v1bot", ROOT / "bots" / "v1" / "bot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V1 = _load_v1()
STREETS = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}


def chaos_bot(seed):
    rng = random.Random(seed)

    def decide(state):
        r = rng.random()
        if r < 0.15:
            return {"action": "fold"}
        if r < 0.40:
            return {"action": "check"}          # invalid when facing a bet -> engine makes it a call
        if r < 0.65:
            return {"action": "call"}
        if r < 0.75:
            return {"action": "raise", "amount": rng.randint(0, 300)}       # often below min raise
        if r < 0.85:
            return {"action": "raise", "amount": state["min_raise_to"] + rng.randint(0, 2000)}
        if r < 0.90:
            return {"action": "all_in"}
        if r < 0.95:
            return {"action": "raise", "amount": 10 ** 7}                   # more than the stack
        return {"action": "dance"}                                        # garbage -> fold
    return decide


def test_shadow_matches_engine_on_every_decision():
    checked = 0
    for match_seed in range(40):
        snapshots = {}

        def make(seed, bid):
            inner = chaos_bot(seed)

            def decide(state):
                nonlocal checked
                hn = int(state["hand_id"].rsplit("_h", 1)[1])
                if hn not in snapshots and state["street"] == "preflop":
                    snapshots[hn] = V1._snapshot(state)
                snap = snapshots.get(hn)
                if snap:
                    stacks, dealer, _ = snap
                    sh = V1.Shadow(stacks, dealer)
                    for e in state["action_log"]:
                        if e["action"] in ("small_blind", "big_blind"):
                            continue
                        sh.apply(e["seat"], e["action"], e.get("amount") or 0)
                    me = state["seat_to_act"]
                    assert sh.street == STREETS[state["street"]]
                    assert sh.pot == state["pot"]
                    assert sh.current_bet == state["current_bet"]
                    assert sh.current_bet - sh.bet[me] == state["amount_owed"]
                    assert sh.stack[me] == state["your_stack"]
                    assert sh.current_bet + sh.min_raise == state["min_raise_to"]
                    checked += 1
                return inner(state)
            return decide

        bots = {f"b{i}": make(match_seed * 10 + i, f"b{i}") for i in range(6)}
        run_match(bots, n_hands=120, seed=match_seed)
    assert checked > 1500


def test_replaying_raw_actions_matches_engine():
    """Replay the RAW actions (what match_action_log shows other bots) and check the
    shadow table normalizes each one exactly like the engine and ends the hand with it."""
    from pokerdl.sim import PokerEngine, STARTING_STACK
    rng = random.Random(7)
    hands = 0
    for h in range(600):
        n = rng.randint(2, 6)
        ids = [f"b{i}" for i in range(n)]
        stacks = {b: rng.choice([STARTING_STACK, rng.randint(30, 25000)]) for b in ids}
        dealer = rng.randrange(n)
        eng = PokerEngine(f"t_h{h}", ids, dealer, stacks, seed=h)
        state = eng.start_hand()
        bots = [chaos_bot(h * 10 + i) for i in range(n)]
        raw = []
        while state["type"] == "action_request":
            seat = state["seat_to_act"]
            a = bots[seat](state)
            raw.append((seat, a.get("action"), a.get("amount")))
            state = eng.apply_action(seat, a)
        sh = V1.Shadow([stacks[b] for b in ids], dealer)
        normalized = [e for e in eng.action_log if e["action"] not in ("small_blind", "big_blind")]
        assert len(normalized) == len(raw)
        for (seat, act, amt), e in zip(raw, normalized):
            assert not sh.done
            a2, m2 = sh.normalize(seat, act, amt)
            assert a2 == e["action"], (act, amt, e)
            if a2 in ("raise", "all_in"):
                assert m2 == e["amount"]
            sh.apply(seat, a2, m2)
        assert sh.done
        hands += 1
    assert hands == 600
