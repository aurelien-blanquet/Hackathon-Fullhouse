"""
Benchmark opponent pool: real FullHouse 2026 entries + strong practice bots + our
synthetic population. External bots come from tools/fetch_opponents.py (external/).

Table kinds (5 opponents each):
  final       5 strong opponents (2/3 elite entries, 1/3 strong practice bots) ~ the live final
  qualifier   2 strong + 3 from the synthetic population ~ open qualifiers (soft field)
  population  the old benchmark: 5 from pokerdl/population.py
  heldout     the 4 real bots never used to train the opponent network + 1 population bot
              (out-of-sample check: the other real bots are in the network's training data)
  unseen      5 bots by the UNSEEN_AUTHORS (21 bots), whose bots are all excluded when training the
              "unseen-authors" network: tables of opponents whose author we never trained on
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

from pokerdl.population import sample_opponents

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from fetch_opponents import BOTS, EXT, bot_path  # noqa: E402

ELITE = ["londrwus", "gunslinger", "tw_dutch", "advit_dcfr", "zealous", "txnujk_final", "gonfdcg_rmc5"]
STRONG = ["advit_bayes", "advit_hydra", "advit_cfr28", "advit_solver", "tw_adaptive", "tw_rangemc", "tw_modeler",
          "v1"]
V0 = str(ROOT / "bots" / "v0" / "bot.py")
OWN = {"v1": str(ROOT / "bots" / "v1" / "bot.py")}


UNSEEN_AUTHORS = ["londrwus", "gonfdcg"]


def unseen_bots():
    from fetch_opponents import AUTHOR
    return sorted(n for n, a in AUTHOR.items() if a in UNSEEN_AUTHORS)


def available():
    missing = [n for n in ELITE + STRONG if n not in OWN and not (EXT / n).exists()]
    if missing:
        raise SystemExit(f"missing external bots {missing}: run  python tools/fetch_opponents.py")


def _spec(name, i):
    return (f"{name}_{i}", "file", OWN.get(name) or bot_path(name))


def _strong(rng, k, i0):
    names = rng.sample(ELITE, min(k, len(ELITE)))
    for j in range(len(names)):                           # 1/3 of seats -> strong practice bots
        if rng.random() < 1 / 3:
            alt = rng.choice([s for s in STRONG if s not in names])
            names[j] = alt
    return [_spec(n, i0 + j) for j, n in enumerate(names)]


def sample_table(rng: random.Random, kind: str):
    if kind == "final":
        return _strong(rng, 5, 0)
    if kind == "qualifier":
        weak = sample_opponents(rng, 3, V0)
        return _strong(rng, 2, 3) + weak
    if kind == "unseen":
        return [_spec(n, j) for j, n in enumerate(rng.sample(unseen_bots(), 5))]
    if kind == "heldout":
        from pokerdl.oppdata import REAL_HELDOUT
        return [_spec(n, j) for j, n in enumerate(REAL_HELDOUT)] + sample_opponents(rng, 1, V0)
    if kind == "population":
        return sample_opponents(rng, 5, V0)
    raise ValueError(kind)


def describe():
    lines = [f"  elite:  " + ", ".join(f"{n} ({BOTS[n][3]})" for n in ELITE),
             f"  strong: " + ", ".join(STRONG)]
    return "\n".join(lines)
