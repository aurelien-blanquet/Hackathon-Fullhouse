"""
Where does a bot win and lose? Plays N population matches and reports playing-style
stats (VPIP, PFR, aggression) and chips won/lost by the hero's line in each hand.

  python scripts/diagnose.py bots/v1/bot.py --matches 60
"""
import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokerdl.population import instantiate, sample_opponents  # noqa: E402
from pokerdl.sim import load_bot, run_match  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hero")
    ap.add_argument("--matches", type=int, default=60)
    ap.add_argument("--seed0", type=int, default=50_000)
    a = ap.parse_args()
    lines = defaultdict(lambda: [0, 0.0])        # line -> [count, bb won]
    style = defaultdict(int)
    big = []
    for k in range(a.matches):
        rng = random.Random(a.seed0 + k)
        specs = sample_opponents(rng, 5, str(ROOT / "bots" / "v0" / "bot.py"))
        seat = rng.randrange(6)
        hero_fn = load_bot(a.hero)
        cur = {}

        def hero(state):
            act = hero_fn(state)
            hid = state["hand_id"]
            if cur.get("hid") != hid:
                cur.clear()
                cur.update(hid=hid, acts=[], start=state["your_stack"] + state["your_bet_this_street"], cards=state["your_cards"])
            cur["acts"].append((state["street"][0], act["action"][0] if act["action"] != "all_in" else "A", state["amount_owed"] > 0))
            cur["board"] = state["community_cards"]
            return act

        def on_end(h, alive, fs):
            if cur.get("hid") != f"m_h{h:04d}" or "HERO" not in fs.get("final_stacks", {}):
                return
            won = (fs["final_stacks"]["HERO"] - cur["start"]) / 100
            pf = [x for x in cur["acts"] if x[0] == "p"]
            style["hands"] += 1
            vpip = any(x[1] in "crA" for x in pf)
            pfr = any(x[1] in "rA" for x in pf)
            style["vpip"] += vpip
            style["pfr"] += pfr
            post = [x for x in cur["acts"] if x[0] != "p"]
            style["post_aggr"] += sum(x[1] in "rA" for x in post)
            style["post_acts"] += len(post)
            style["post_fold_facing"] += sum(x[1] == "f" and x[2] for x in post)
            style["post_facing"] += sum(x[2] for x in post)
            line = ("raise" if pfr else "call" if vpip else "fold/check") + " pre"
            if post:
                line += " / " + ("aggr post" if any(x[1] in "rA" for x in post) else "passive post")
            lines[line][0] += 1
            lines[line][1] += won
            if abs(won) >= 60:
                big.append((round(won), cur["cards"], cur["board"], "".join(f"{x[0]}{x[1]}" for x in cur["acts"])))

        opp = [(s[0], instantiate(s, (a.seed0 + k) * 31 + i)) for i, s in enumerate(specs)]
        order = opp[:seat] + [("HERO", hero)] + opp[seat:]
        run_match(dict(order), n_hands=400, seed=a.seed0 + k, on_hand_end=on_end)
    h = max(1, style["hands"])
    print(f"hands {style['hands']}  VPIP {style['vpip'] / h:.0%}  PFR {style['pfr'] / h:.0%}  "
          f"postflop aggression {style['post_aggr'] / max(1, style['post_acts']):.0%}  "
          f"fold when facing a bet postflop {style['post_fold_facing'] / max(1, style['post_facing']):.0%}")
    print("\nchips by line:")
    for line, (c, w) in sorted(lines.items(), key=lambda kv: kv[1][1]):
        print(f"  {line:32s} {c:6d} hands  {w:+9.0f} bb  ({w / c:+.2f} bb/hand)")
    big.sort()
    print("\nbiggest losses:", *big[:8], sep="\n  ")
    print("biggest wins:", *big[-5:], sep="\n  ")


if __name__ == "__main__":
    main()
