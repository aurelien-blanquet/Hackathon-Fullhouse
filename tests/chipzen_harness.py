"""
Play the Chipzen adapter (chipzen/bot.py) inside our engine, translating every state
into what Chipzen sends: chips x2 (blinds 100/200 -> exercises the rescaling), fixed
seats with busted seats at 0, Chipzen action names, round_start / round_result hooks.
eval7 is hidden while the bot loads, as in the Chipzen sandbox.

  python tests/chipzen_harness.py --matches 6 --players 2
"""
import argparse
import importlib
import logging
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "chipzen"))
from pokerdl.population import instantiate, sample_opponents  # noqa: E402
from pokerdl.sim import PokerEngine, STARTING_STACK, load_bot  # noqa: E402

X = 2   # chipzen chips = engine chips * X


def load_adapter():
    saved = sys.modules.get("eval7")
    sys.modules["eval7"] = None                  # simulate the Chipzen sandbox
    for m in ("pokercore", "bot"):
        sys.modules.pop(m, None)
    try:
        core = importlib.import_module("pokercore")
        adapter = importlib.import_module("bot")
    finally:
        if saved is not None:
            sys.modules["eval7"] = saved
        else:
            sys.modules.pop("eval7", None)
    assert core.eval7 is None, "eval7 should be hidden"
    return adapter


def to_cz_history(log, alive, all_ids):
    out = []
    names = {"small_blind": "post_small_blind", "big_blind": "post_big_blind"}
    for e in log:
        seat = all_ids.index(alive[e["seat"]])
        a = e["action"]
        amt = e.get("amount") or 0
        if a in names:
            out.append({"seat": seat, "action": names[a], "amount": amt * X, "phase": "preflop", "is_timeout": False})
        elif a == "all_in":
            out.append({"seat": seat, "action": "raise", "amount": amt * X, "phase": "preflop", "is_timeout": False})
        else:
            out.append({"seat": seat, "action": a, "amount": amt * X, "phase": "preflop", "is_timeout": False})
    return out


def play(seed, n_players, adapter_mod, use_adapter=True):
    from chipzen import GameState
    from chipzen.models import Card
    rng = random.Random(seed)
    specs = sample_opponents(rng, n_players - 1, str(ROOT / "bots" / "v0" / "bot.py"))
    hero_seat = rng.randrange(n_players)
    opp = [(s[0], instantiate(s, seed * 31 + i)) for i, s in enumerate(specs)]
    order = opp[:hero_seat] + [("HERO", None)] + opp[hero_seat:]
    ids = [b for b, _ in order]
    fns = dict(order)
    if use_adapter:
        bot = adapter_mod.PokerDLBot()
        bot.on_match_start({"your_seat": hero_seat, "game_config": {"big_blind": 100 * X, "small_blind": 50 * X},
                            "seats": [{"seat": i, "participant_id": f"p_{b}", "is_self": b == "HERO"}
                                      for i, b in enumerate(ids)]})
    else:
        fns["HERO"] = load_bot(str(ROOT / "bots" / "v2" / "bot.py"))
    stacks = {b: STARTING_STACK for b in ids}
    match_log = []
    dealer = 0
    stats = {"decisions": 0, "fallback": 0, "ms": []}
    for h in range(400):
        alive = [b for b in ids if stacks[b] > 0]
        if len(alive) < 2 or "HERO" not in alive:
            break
        d = dealer % len(alive)
        eng = PokerEngine(f"m_h{h:04d}", alive, d, {b: stacks[b] for b in alive}, seed * 100003 + h)
        state = eng.start_hand()
        if use_adapter:
            hero_cards = eng.hole_cards["HERO"] if hasattr(eng, "hole_cards") else None
            bot.on_round_start({"state": {"hand_number": h + 1, "dealer_seat": ids.index(alive[d]),
                                          "stacks": [stacks[b] * X for b in ids], "your_hole_cards": []}})
        while state["type"] == "action_request":
            seat = state["seat_to_act"]
            bid = alive[seat]
            state["match_action_log"] = match_log[-200:]
            if bid == "HERO" and use_adapter:
                me = state["players"][seat]
                owed = state["amount_owed"]
                can_raise = state["your_stack"] > owed and any(
                    not p["is_folded"] and not p["is_all_in"] and p["seat"] != seat for p in state["players"])
                valid = (["fold", "call"] if owed > 0 else ["check"]) + (["raise"] if can_raise else [])
                cur = {b: 0 for b in ids}
                for p in state["players"]:
                    cur[alive[p["seat"]]] = p["stack"]
                gs = GameState(
                    hand_number=h + 1, phase=state["street"],
                    hole_cards=[Card.from_str(c) for c in state["your_cards"]],
                    board=[Card.from_str(c) for c in state["community_cards"]],
                    pot=state["pot"] * X, your_stack=state["your_stack"] * X,
                    opponent_stacks=[cur[b] * X for b in ids if b != "HERO"],
                    your_seat=ids.index("HERO"), dealer_seat=ids.index(alive[d]),
                    to_call=owed * X, min_raise=state["min_raise_to"] * X,
                    max_raise=(state["your_stack"] + state["your_bet_this_street"]) * X,
                    valid_actions=valid, action_history=to_cz_history(state["action_log"], alive, ids))
                t = time.perf_counter()
                a = bot.decide(gs)
                stats["ms"].append((time.perf_counter() - t) * 1000)
                stats["decisions"] += 1
                act = {"action": a.action}
                if a.action == "raise":
                    act["amount"] = int(a.amount) // X
                assert a.action in valid, (a, valid)
            else:
                try:
                    act = fns[bid](state)
                except Exception:
                    act = {"action": "fold"}
            match_log.append({"hand_num": h, "seat": seat, "bot_id": bid, "action": act.get("action"),
                              "amount": act.get("amount")})
            state = eng.apply_action(seat, act)
        if use_adapter:
            bot.on_round_result({"result": {"hand_number": h + 1, "action_history": to_cz_history(
                eng.action_log, alive, ids)}})
        stacks.update(state["final_stacks"])
        dealer += 1
    return (stacks["HERO"] - STARTING_STACK) / 100, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=6)
    ap.add_argument("--players", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    adapter = load_adapter()
    fallbacks = []

    class Count(logging.Handler):
        def emit(self, rec):
            msg = rec.getMessage()
            if "via=fallback" in msg or "via=error" in msg or rec.levelno >= logging.WARNING:
                fallbacks.append(msg[:200])
    lg = logging.getLogger("poker-dl")
    lg.addHandler(Count())
    lg.setLevel(logging.INFO)
    lg.propagate = False
    res_a, res_d, ms, dec = [], [], [], 0
    for k in range(a.matches):
        ra, st = play(70_000 + k, a.players, adapter, True)
        rd, _ = play(70_000 + k, a.players, adapter, False)
        res_a.append(ra)
        res_d.append(rd)
        ms += st["ms"]
        dec += st["decisions"]
    ms.sort()
    print(f"{a.matches} matches, {a.players} players: adapter {sum(res_a) / len(res_a):+.0f} bb/match, "
          f"v2 direct {sum(res_d) / len(res_d):+.0f} bb/match (same tables)")
    print(f"{dec} adapter decisions, {len(fallbacks)} fallbacks/warnings; decide() median {ms[len(ms) // 2]:.0f} ms, "
          f"max {ms[-1]:.0f} ms (full core, pure-Python evaluator)")
    for f in fallbacks[:5]:
        print("  ", f)


if __name__ == "__main__":
    main()
