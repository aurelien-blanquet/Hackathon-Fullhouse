"""
Where does HERO lose chips compared with a reference bot? Decision-level, low-noise.

HERO plays benchmark tables as usual. At each of its decisions a reference bot (by
default londrwus, 1st/~500 in the 2026 qualifiers) is shown the SAME state and asked what
it would do. Where they disagree, the process is forked (every bot's memory copied
exactly) and the rest of the hand is played out R times with HERO's action and R times
with the reference action, each time with a different deal of the cards still to come
(the same R deals for both actions: paired). HERO's own later decisions are made by HERO.

    gain = mean over deals of [chips(reference action) - chips(HERO action)]

> 0 means HERO would have done better copying the reference in that spot. The match then
continues with HERO's real action. Summing gains by spot type shows which kinds of
decisions cost the most bb per match, with confidence intervals, from tens of matches
instead of thousands.

  python scripts/spot_gap.py bots/v2/bot.py --ref londrwus --matches 20 --deals 8
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

ARGS = None


def norm(action, st):
    """Comparable action: fold / check / call / bet-<size bucket> (fraction of pot after calling)."""
    a = (action or {}).get("action")
    owed, pot = st["amount_owed"], st["pot"]
    stack = st["your_stack"]
    if a == "check" and owed > 0:
        a = "call"
    if a == "call" and owed == 0:
        a = "check"
    if a == "call" and owed >= stack:
        a = "allin"
    if a in ("raise", "all_in"):
        to = stack + st["your_bet_this_street"] if a == "all_in" else int(action.get("amount") or 0)
        if to >= stack + st["your_bet_this_street"]:
            return "allin"
        add = to - st["your_bet_this_street"] - owed               # chips beyond the call
        frac = add / max(1, pot + owed)
        return "bet<0.5" if frac < 0.5 else "bet0.5-1" if frac < 1.0 else "bet>1"
    return a or "fold"


def spot_type(st):
    owed = st["amount_owed"]
    street = st["street"]
    if street == "preflop":
        raised = any(e["action"] in ("raise", "all_in") for e in st["action_log"][2:])
        return "preflop " + ("vs raise" if raised else ("first in" if owed > 0 and not any(
            e["action"] == "call" for e in st["action_log"][2:]) else "limped/blind"))
    return f"{street} {'facing bet' if owed > 0 else 'checked to'}"


def rollout(eng, ids, bots, alive_start, hero, stacks0, first_action, deal_seed, match_log):
    """In a forked child: shuffle the undealt cards, apply first_action for HERO, finish the hand."""
    import eval7.xorshift_rand
    rng = random.Random(deal_seed)
    tail = eng._deck_cards[eng._deck_idx:]
    rng.shuffle(tail)
    eng._deck_cards[eng._deck_idx:] = tail
    random.seed(deal_seed)
    np.random.seed(deal_seed % 2**32)
    eval7.xorshift_rand.seed(deal_seed)
    seat = ids.index(hero)
    state = eng.apply_action(seat, first_action)
    while state["type"] == "action_request":
        state["match_action_log"] = match_log[-200:]
        s = state["seat_to_act"]
        try:
            act = bots[ids[s]](state)
        except Exception:
            act = {"action": "fold"}
        match_log.append({"hand_num": -1, "seat": s, "bot_id": ids[s], "action": act.get("action"),
                          "amount": act.get("amount")})
        state = eng.apply_action(s, act)
    return state["final_stacks"][hero] - stacks0[hero]


def forked(fn, *args):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                           # child
        os.close(r)
        try:
            out = fn(*args)
        except Exception as e:
            out = ("error", repr(e))
        os.write(w, pickle.dumps(out))
        os.close(w)
        os._exit(0)
    os.close(w)
    data = b""
    while True:
        chunk = os.read(r, 65536)
        if not chunk:
            break
        data += chunk
    os.close(r)
    os.waitpid(pid, 0)
    return pickle.loads(data)


def play(k):
    import eval7.xorshift_rand
    from compare import sample_table
    from fetch_opponents import bot_path
    from pokerdl.population import instantiate
    from pokerdl.sim import STARTING_STACK, PokerEngine, load_bot
    a = ARGS
    rng = random.Random(a.seed0 + k)
    kind = a.pool if a.pool != "mixed" else ("final" if k % 2 == 0 else "qualifier")
    specs = sample_table(rng, kind)
    seat = rng.randrange(6)
    seed = a.seed0 + k
    random.seed(seed * 7 + 1)
    np.random.seed((seed * 7 + 1) % 2**32)
    eval7.xorshift_rand.seed(seed * 7 + 1)
    opp = [(s[0], instantiate(s, seed * 31 + i)) for i, s in enumerate(specs)]
    order = opp[:seat] + [("HERO", load_bot(a.hero))] + opp[seat:]
    bots = dict(order)
    ref = load_bot(a.ref if a.ref.endswith(".py") else bot_path(a.ref))
    ids_all = list(bots)
    stacks = {b: STARTING_STACK for b in ids_all}
    match_log, rows = [], []
    dealer = 0
    for h in range(400):
        alive = [b for b in ids_all if stacks[b] > 0]
        if len(alive) < 2 or "HERO" not in alive:
            break
        eng = PokerEngine(f"m_h{h:04d}", alive, dealer % len(alive), {b: stacks[b] for b in alive},
                          seed * 1000003 + h)
        state = eng.start_hand()
        stacks0 = dict(stacks)
        while state["type"] == "action_request":
            state["match_action_log"] = match_log[-200:]
            s = state["seat_to_act"]
            bid = alive[s]
            try:
                act = bots[bid](state)
            except Exception:
                act = {"action": "fold"}
            if bid == "HERO":
                try:
                    alt = ref(dict(state))
                except Exception:
                    alt = None
                na, nr = norm(act, state), norm(alt, state) if alt else None
                if alt and na != nr:
                    gains = []
                    for r in range(a.deals):
                        ds = seed * 7919 + h * 131 + len(match_log) * 17 + r
                        args = (eng, alive, bots, alive, "HERO", stacks0)
                        g_ref = forked(rollout, *args, alt, ds, list(match_log))
                        g_hero = forked(rollout, *args, act, ds, list(match_log))
                        if isinstance(g_ref, tuple) or isinstance(g_hero, tuple):
                            continue
                        gains.append((g_ref - g_hero) / 100)
                    if gains:
                        rows.append({"k": k, "table": kind, "spot": spot_type(state), "hero": na, "ref": nr,
                                     "pot_bb": state["pot"] / 100, "gain": float(np.mean(gains)),
                                     "gain_sd": float(np.std(gains))})
                else:
                    rows.append({"k": k, "table": kind, "spot": spot_type(state), "hero": na, "ref": nr,
                                 "pot_bb": state["pot"] / 100, "gain": 0.0, "gain_sd": 0.0})
            match_log.append({"hand_num": h, "seat": s, "bot_id": bid, "action": act.get("action"),
                              "amount": act.get("amount")})
            state = eng.apply_action(s, act)
        stacks.update(state["final_stacks"])
        dealer += 1
    return rows


def init(args):
    global ARGS
    ARGS = args


def report(rows, matches):
    print(f"\n{len(rows)} HERO decisions in {matches} matches; agreement with the reference: "
          f"{np.mean([r['hero'] == r['ref'] for r in rows]):.0%}")
    print("bb/match HERO would gain by copying the reference, by spot (95% CI over matches):\n")

    def per_match(sel):
        v = np.zeros(matches)
        ks = sorted({r["k"] for r in rows})
        idx = {k: i for i, k in enumerate(ks)}
        for r in rows:
            if sel(r):
                v[idx[r["k"]]] += r["gain"]
        return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(matches)

    m, h = per_match(lambda r: True)
    print(f"  {'ALL':44s} {m:+7.1f} ± {h:5.1f}")
    groups = defaultdict(int)
    for r in rows:
        if r["hero"] != r["ref"]:
            groups[(r["spot"], r["hero"], r["ref"])] += 1
    by_spot = sorted({g[0] for g in groups})
    for sp in by_spot:
        m, h = per_match(lambda r: r["spot"] == sp)
        n = sum(1 for r in rows if r["spot"] == sp)
        nd = sum(1 for r in rows if r["spot"] == sp and r["hero"] != r["ref"])
        print(f"  {sp:44s} {m:+7.1f} ± {h:5.1f}   ({nd}/{n} decisions differ)")
    print("\nlargest disagreement types (HERO -> reference):")
    tot = []
    for (sp, hz, rf), n in groups.items():
        m, h = per_match(lambda r, sp=sp, hz=hz, rf=rf: r["spot"] == sp and r["hero"] == hz and r["ref"] == rf)
        tot.append((m, h, n, sp, hz, rf))
    for m, h, n, sp, hz, rf in sorted(tot, key=lambda t: -abs(t[0]))[:15]:
        print(f"  {sp:24s} {hz:>9s} -> {rf:9s} n={n:4d}  {m:+6.1f} ± {h:5.1f} bb/match")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hero")
    ap.add_argument("--ref", default="londrwus", help="external bot name or path to a bot.py")
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--deals", type=int, default=8, help="paired rollouts per disagreement")
    ap.add_argument("--pool", default="mixed")
    ap.add_argument("--seed0", type=int, default=80_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="/tmp/spot_gap.json")
    ap.add_argument("--report", help="only print the report of a saved --out file")
    a = ap.parse_args()
    if a.report:
        rows = json.load(open(a.report))
        report(rows, len({r["k"] for r in rows}))
        return
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    t = time.time()
    with Pool(a.workers, initializer=init, initargs=(a,)) as p:
        rows = [r for rs in p.map(play, range(a.matches), chunksize=1) for r in rs]
    json.dump(rows, open(a.out, "w"))
    print(f"done in {time.time() - t:.0f}s -> {a.out}")
    report(rows, a.matches)


if __name__ == "__main__":
    main()
