"""
Chipzen-like test: HEADS-UP, blinds rising x1.5 every 15 hands, played until one
player is eliminated (as in the Chipzen arena). The bot runs through the real
Chipzen adapter (chipzen/bot.py), eval7 hidden, exactly as in the upload.

Paired design: match k always uses the same opponent, seat and card seeds, so two
bot versions can be compared on identical matches.

  python tests/chipzen_hu.py --bot-dir chipzen --matches 200 --out /tmp/new.json
  python tests/chipzen_hu.py --compare /tmp/old.json /tmp/new.json
"""
import argparse
import importlib
import json
import math
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LEVELS = [(50, 100), (75, 150), (100, 200), (150, 300), (200, 400), (300, 600), (400, 800),
          (600, 1200), (800, 1600), (1000, 2000), (1500, 3000), (2000, 4000)]
HANDS_PER_LEVEL = 15
MAX_HANDS = 400
BOT_DIR = None
POOL = "population"
_ADAPTER = None


def load_adapter(bot_dir):
    sys.path.insert(0, str(bot_dir))
    saved = sys.modules.get("eval7")
    sys.modules["eval7"] = None                      # as in the Chipzen sandbox
    for m in ("pokercore", "bot"):
        sys.modules.pop(m, None)
    try:
        importlib.import_module("pokercore")
        adapter = importlib.import_module("bot")
        sys.modules.pop("bot", None)          # free the name: opponents ship their own `bot` package
        sys.path.remove(str(bot_dir))
    finally:
        if saved is not None:
            sys.modules["eval7"] = saved
        else:
            sys.modules.pop("eval7", None)
    return adapter


def cz_history(log, alive, ids):
    names = {"small_blind": "post_small_blind", "big_blind": "post_big_blind", "all_in": "raise"}
    return [{"seat": ids.index(alive[e["seat"]]), "action": names.get(e["action"], e["action"]),
             "amount": e.get("amount") or 0, "phase": "preflop", "is_timeout": False} for e in log]


def play(k):
    from chipzen import GameState
    from chipzen.models import Card
    from pokerdl.population import instantiate, sample_opponents
    from pokerdl.sim import PokerEngine
    import engine_game                                   # on sys.path once pokerdl.sim is imported
    global _ADAPTER
    if _ADAPTER is None:
        _ADAPTER = load_adapter(BOT_DIR)
    seed = 300_000 + k
    rng = random.Random(seed)
    if POOL == "strong":                                  # real FullHouse 2026 entries + practice bots
        from pokerdl.pool import ELITE, STRONG, _spec
        spec = _spec(rng.choice(ELITE + ELITE + STRONG), 0)
    else:
        spec = sample_opponents(rng, 1, str(ROOT / "bots" / "v0" / "bot.py"))[0]
    random.seed(seed); __import__("numpy").random.seed(seed % 2**32)
    __import__("eval7.xorshift_rand").xorshift_rand.seed(seed)
    opp_fn = instantiate(spec, seed * 31)
    hero_seat = rng.randrange(2)
    ids = ["HERO", spec[0]] if hero_seat == 0 else [spec[0], "HERO"]
    bot = _ADAPTER.PokerDLBot()
    bot.on_match_start({"your_seat": hero_seat, "game_config": {"small_blind": 50, "big_blind": 100},
                        "seats": [{"seat": i, "participant_id": f"p_{b}", "is_self": b == "HERO"}
                                  for i, b in enumerate(ids)]})
    stacks = {b: 10_000 for b in ids}
    match_log = []
    errors = 0
    h = 0
    for h in range(MAX_HANDS):
        if min(stacks.values()) <= 0:
            break
        sb, bb = LEVELS[min(h // HANDS_PER_LEVEL, len(LEVELS) - 1)]
        engine_game.SMALL_BLIND, engine_game.BIG_BLIND = sb, bb
        d = h % 2
        eng = PokerEngine(f"m_h{h:04d}", ids, d, dict(stacks), seed * 100003 + h)
        state = eng.start_hand()
        bot.on_round_start({"state": {"hand_number": h + 1, "dealer_seat": d,
                                      "stacks": [stacks[b] for b in ids]}})
        while state["type"] == "action_request":
            seat = state["seat_to_act"]
            state["match_action_log"] = match_log[-200:]
            if ids[seat] == "HERO":
                owed = state["amount_owed"]
                other = state["players"][1 - seat]
                can_raise = state["your_stack"] > owed and not other["is_all_in"] and not other["is_folded"]
                valid = (["fold", "call"] if owed > 0 else ["check"]) + (["raise"] if can_raise else [])
                gs = GameState(
                    hand_number=h + 1, phase=state["street"],
                    hole_cards=[Card.from_str(c) for c in state["your_cards"]],
                    board=[Card.from_str(c) for c in state["community_cards"]],
                    pot=state["pot"], your_stack=state["your_stack"],
                    opponent_stacks=[other["stack"]], your_seat=seat, dealer_seat=d,
                    to_call=owed, min_raise=state["min_raise_to"],
                    max_raise=state["your_stack"] + state["your_bet_this_street"],
                    valid_actions=valid, action_history=cz_history(state["action_log"], ids, ids))
                a = bot.decide(gs)
                act = {"action": a.action}
                if a.action == "raise":
                    act["amount"] = int(a.amount)
            else:
                try:
                    act = opp_fn(state)
                except Exception:
                    act = {"action": "fold"}
                    errors += 1
            match_log.append({"hand_num": h, "seat": seat, "bot_id": ids[seat],
                              "action": act.get("action"), "amount": act.get("amount")})
            state = eng.apply_action(seat, act)
        bot.on_round_result({"result": {"hand_number": h + 1,
                                        "action_history": cz_history(eng.action_log, ids, ids)}})
        stacks.update(state["final_stacks"])
    engine_game.SMALL_BLIND, engine_game.BIG_BLIND = 50, 100
    won = stacks["HERO"] > stacks[spec[0]]
    return {"k": k, "won": int(won), "hands": h + 1, "opp": spec[0].rsplit("_", 1)[0], "hero_chips": stacks["HERO"]}


def init(bot_dir, pool):
    global BOT_DIR, POOL
    BOT_DIR, POOL = bot_dir, pool


def run(bot_dir, matches, workers, out, pool="population"):
    t = time.time()
    with Pool(workers, initializer=init, initargs=(str(Path(bot_dir).resolve()), pool)) as p:
        res = p.map(play, range(matches), chunksize=4)
    json.dump(res, open(out, "w"))
    w = sum(r["won"] for r in res) / len(res)
    se = math.sqrt(w * (1 - w) / len(res))
    print(f"{bot_dir}: won {w:.1%} ± {1.96 * se:.1%} of {len(res)} heads-up matches "
          f"(median {sorted(r['hands'] for r in res)[len(res) // 2]} hands) in {time.time() - t:.0f}s")
    by = {}
    for r in res:
        by.setdefault(r["opp"], []).append(r["won"])
    print("  by opponent:", ", ".join(f"{o} {sum(v) / len(v):.0%} (n={len(v)})" for o, v in sorted(by.items())))


def compare(a_path, b_path):
    A = {r["k"]: r for r in json.load(open(a_path))}
    B = {r["k"]: r for r in json.load(open(b_path))}
    ks = sorted(set(A) & set(B))
    d = [B[k]["won"] - A[k]["won"] for k in ks]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    wa = sum(A[k]["won"] for k in ks) / len(ks)
    wb = sum(B[k]["won"] for k in ks) / len(ks)
    print(f"{len(ks)} identical matches: {Path(a_path).stem} wins {wa:.1%}, {Path(b_path).stem} wins {wb:.1%}; "
          f"difference {m:+.1%} ± {1.96 * sd / math.sqrt(len(d)):.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot-dir", default=str(ROOT / "chipzen"))
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="/tmp/chipzen_hu.json")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--pool", default="population", choices=["population", "strong"])
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        run(a.bot_dir, a.matches, a.workers, a.out, a.pool)
