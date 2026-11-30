# Solution in training/solutions/ex1_poker_math.py — try on your own first!
"""
Exercise 1 — The poker maths every bot is built on.            (~45 min)

Run:  python training/ex1_poker_math.py
Each function has a check; the script tells you what passes.
Conventions follow the engine: chips, blinds 50/100, `pot` already includes
every bet made so far (including the bet you are facing).
"""
import math
import random
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pokerdl").is_dir())
sys.path.insert(0, str(ROOT))
from pokerdl.cards import mc_equity  # noqa: E402


# 1. POT ODDS ---------------------------------------------------------------
def pot_odds(pot: int, to_call: int) -> float:
    """Minimum equity needed to call profitably (ignoring future betting).
    You risk `to_call` to win the final pot `pot + to_call`."""
    return to_call / (pot + to_call)



# 2. EV OF A CALL -------------------------------------------------------------
def ev_call(equity: float, pot: int, to_call: int) -> float:
    """Expected chip gain of calling vs folding (chips already in the pot are sunk).
    Win: +pot (you get the pot back plus your call). Lose: -to_call."""
    win_ev = equity * pot
    lose_ev = (1 - equity) * to_call
    return win_ev - lose_ev



# 3. EV OF A BET -------------------------------------------------------------
def ev_bet(pot: int, bet: int, fold_prob: float, equity_when_called: float) -> float:
    """You bet `bet` into `pot`. Villain folds with prob fold_prob (you win pot),
    otherwise calls and you realise `equity_when_called` of a pot of pot + 2*bet."""
    return fold_prob * pot + (1 - fold_prob) * equity_when_called * (pot + 2 * bet)


def bluff_breakeven(pot: int, bet: int) -> float:
    """How often must a pure bluff (0 equity) work to break even?"""
    return bet / (pot + bet)


# 4. MINIMUM DEFENCE FREQUENCY -------------------------------------------------
def mdf(pot_before_bet: int, bet: int) -> float:
    """Fraction of your range you must continue with so that villain's
    any-two-cards bluff does not auto-profit. = 1 - bluff_breakeven."""
    return pot_before_bet/(pot_before_bet + bet)


# 5. STACK-TO-POT RATIO ---------------------------------------------------------
def spr(effective_stack: int, pot: int) -> float:
    """Low SPR (<3): commit with top pair+. High SPR (>10): need strong hands to stack off."""
    return effective_stack / pot


# 6. MEASURING A BOT ------------------------------------------------------------
def bb_per_100(chip_delta: int, hands: int, big_blind: int = 100) -> float:
    """How many big blinds per 100 hands did the bot make?"""
    return chip_delta / hands * 100 / big_blind


def ci95(results: list[float]) -> tuple[float, float]:
    """Mean and 95% half-width (normal approx) of per-match results."""
    mean = sum(results)/len(results)
    variance = sum((x - mean) ** 2 for x in results )
    return mean, 0.95 * math.sqrt(variance / len(results))

def matches_needed(sd_per_match: float, edge: float) -> int:
    """How many matches before a true edge of `edge` (same units as sd) is
    2 standard errors from zero? Solve 2*sd/sqrt(n) = edge."""
    return math.ceil((2 * sd_per_match / edge) ** 2)


# 7. EQUITY BY SIMULATION --------------------------------------------------------
def equity_estimate(hole, board, n_opp, n_samples=20000):
    return mc_equity(hole, board, n_opp, n_samples, random.Random(0))


# ------------------------------------------------------------------------------
def _close(a, b, tol=1e-6):
    return abs(a - b) < tol


CHECKS = [
    ("pot_odds: pot 300, call 100 -> 25%", lambda: _close(pot_odds(300, 100), 0.25)),
    ("ev_call: 30% equity, pot 300, call 100 -> +20", lambda: _close(ev_call(0.30, 300, 100), 20)),
    ("ev_call is 0 exactly at pot odds", lambda: _close(ev_call(pot_odds(450, 150), 450, 150), 0)),
    ("ev_bet: pot 200, bet 100, 50% folds, 40% eq -> +130", lambda: _close(ev_bet(200, 100, 0.5, 0.4), 130)),
    ("bluff_breakeven: pot-size bet -> 50%", lambda: _close(bluff_breakeven(200, 200), 0.5)),
    ("mdf: half-pot bet -> 66.7%", lambda: _close(mdf(200, 100), 2 / 3)),
    ("spr: 9000 behind, pot 1000 -> 9", lambda: _close(spr(9000, 1000), 9)),
    ("bb_per_100: +4000 chips over 400 hands -> +10", lambda: _close(bb_per_100(4000, 400), 10)),
    ("ci95 of [1,2,3] -> mean 2", lambda: _close(ci95([1, 2, 3])[0], 2)),
    ("matches_needed: sd 60, edge 5 -> 576", lambda: matches_needed(60, 5) == 576),
    ("AA vs 1 random hand ~ 85%", lambda: abs(equity_estimate(["As", "Ah"], [], 1) - 0.85) < 0.01),
    ("AA vs 5 random hands ~ 49%", lambda: abs(equity_estimate(["As", "Ah"], [], 5) - 0.49) < 0.015),
    # vs a RANDOM hand. Vs a real betting range (which hits the board more) it is far lower.
    ("A5hh on Kh9h2c vs 1 random hand ~ 67%",
     lambda: abs(equity_estimate(["Ah", "5h"], ["Kh", "9h", "2c"], 1) - 0.67) < 0.015),
]

if __name__ == "__main__":
    ok = 0
    for name, fn in CHECKS:
        try:
            passed = bool(fn())
        except NotImplementedError:
            passed = None
        except Exception as e:  # noqa: BLE001
            passed = False
            name += f"   [{type(e).__name__}: {e}]"
        ok += passed is True
        print({True: "PASS", False: "FAIL", None: "TODO"}[passed], name)
    print(f"\n{ok}/{len(CHECKS)} passed")
