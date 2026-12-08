"""
Fast in-process match simulator.

Mirrors sandbox/match.py from the official engine (stacks carry over between
hands, dealer rotates, busted bots leave, `match_action_log` injected), but
calls bots as plain Python functions instead of subprocesses -> ~100x faster.
Use it for training and benchmarking; use the official match.py/validator
only as a final check before submitting.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor"))
from engine_game import PokerEngine, STARTING_STACK  # noqa: E402

MATCH_LOG_MAX_ENTRIES = 200
REFBOTS = {p.stem: str(p) for p in (ROOT / "vendor" / "refbots").glob("*.py")}


def load_bot(path: str) -> Callable[[dict], dict]:
    """Import a bot.py as a fresh module (fresh globals = fresh match, like prod)."""
    path = os.path.abspath(path)
    bot_dir = os.path.dirname(path)
    os.environ["BOT_DATA_DIR"] = os.path.join(bot_dir, "data")
    spec = importlib.util.spec_from_file_location(f"bot_{uuid.uuid4().hex[:8]}", path)
    mod = importlib.util.module_from_spec(spec)
    # the bot's own folder must win imports while it loads (bots from different authors
    # ship modules with the same names, e.g. bot/ vs bot.py), and must not leak afterwards
    sys.path.insert(0, bot_dir)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = [p for p in sys.path                   # incl. subfolders the bot added itself
                       if not (os.path.abspath(p) + os.sep).startswith(bot_dir + os.sep)]
    # Bots shipped as packages (bot/, src/) import helper modules that Python caches in
    # sys.modules; drop the ones living in this bot's folder so the next load_bot gets
    # fresh module state (= a fresh match), like the real sandbox.
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if f and os.path.abspath(f).startswith(bot_dir + os.sep):
            del sys.modules[name]
    return mod.decide


def run_match(bots: dict[str, Callable[[dict], dict]], n_hands: int = 400,
              seed: int | None = None, on_hand_end: Callable | None = None,
              luck_adjust: bool = False) -> dict:
    """bots: {bot_id: decide_fn}. Seat order = dict order. Returns chip deltas.
    luck_adjust: also return `luck` (expected - actual all-in payouts, see pokerdl/luck.py);
    chip_delta + luck is an unbiased, lower-variance result."""
    engine_cls = PokerEngine
    if luck_adjust:
        from pokerdl.luck import LuckEngine
        engine_cls = LuckEngine
    ids = list(bots)
    stacks = {b: STARTING_STACK for b in ids}
    match_log: list[dict] = []
    errors = {b: 0 for b in ids}
    luck = {b: 0.0 for b in ids}
    dealer = 0
    hands_played = 0
    for h in range(n_hands):
        alive = [b for b in ids if stacks[b] > 0]
        if len(alive) < 2:
            break
        hseed = (seed * 1000003 + h) if seed is not None else None
        eng = engine_cls(f"m_h{h:04d}", alive, dealer % len(alive),
                          {b: stacks[b] for b in alive}, hseed)
        state = eng.start_hand()
        while state["type"] == "action_request":
            state["match_action_log"] = match_log[-MATCH_LOG_MAX_ENTRIES:]
            seat = state["seat_to_act"]
            bid = alive[seat]
            try:
                action = bots[bid](state)
                if not isinstance(action, dict) or "action" not in action:
                    raise ValueError("bad action")
            except Exception:
                errors[bid] += 1
                action = {"action": "fold"}
            match_log.append({"hand_num": h, "seat": seat, "bot_id": bid,
                              "action": action.get("action"), "amount": action.get("amount")})
            state = eng.apply_action(seat, action)
        stacks.update(state["final_stacks"])
        for b, v in getattr(eng, "luck", {}).items():
            luck[b] += v
        if on_hand_end:
            on_hand_end(h, alive, state)
        dealer += 1
        hands_played += 1
    return {"chip_delta": {b: stacks[b] - STARTING_STACK for b in ids},
            "hands": hands_played, "errors": errors, "luck": luck}
