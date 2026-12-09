"""
Download strong public FullHouse 2026 bots into external/ (git-ignored) for benchmarking.

All are MIT-licensed public repos, pinned to the commit we reviewed (no network,
subprocess, exec, pickle or file writes in the bot code). We never commit their
code; this script recreates external/ on any machine:

  python tools/fetch_opponents.py            # then: python scripts/bench.py ...

Each bot ends up as external/<name>/bot.py (or a shim) with its data/ beside it,
loadable with pokerdl.sim.load_bot.
"""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "external"
SRC = EXT / "_src"

REPOS = {
    "tumbleweed": ("TimoJanssen1/tumbleweed", "38b701d907b2fe1caf7149c8eedfec5c29b77a77"),
    "advit": ("advitrocks9/fullhouse-bot", "e504793d480b1b975f25258d25939b45c6dbd5a4"),
    "txnujk": ("txnujk09/fullhouse-poker-bot", "4fe154318949aa60430682416f148733c6f0d564"),
    "zealous": ("ZealousEar/PokerBot", "12bb1b25186d7f5ed4715e759d2da6d9be4e318c"),
    "londrwus": ("londrwus/fullhouse-poker-bot", "7f555af4e09baec79f609b5c174169b778667840"),
    "gonfdcg": ("gonfdcg/FH-poker-bots", "1eebe8b8461c91ec2a1fb4ef0c07d5d8dfb8fa6f"),
}

# name: (repo key, how, path in repo, note)  how = dir (folder with bot.py [+data/]) | file | zip | package
BOTS = {
    "londrwus": ("londrwus", "file", "bot.py", "1st/~500 qualifiers, 26th final"),
    "gunslinger": ("tumbleweed", "dir", "bots/gunslinger", "4th in the final"),
    "tw_dutch": ("tumbleweed", "dir", "bots/tumbleweeddutch_v21", "14th qualifier 2"),
    "advit_dcfr": ("advit", "package", "bot", "Deep CFR, 12th/500+, 15th final"),
    "zealous": ("zealous", "zip", "submissions/v_final.zip", "top-40 finalist"),
    "txnujk_final": ("txnujk", "dir", "bots/floorfix", "top-64 finalist (submitted version)"),
    "gonfdcg_rmc5": ("gonfdcg", "dir", "bots/rangemc_v5", "range Monte Carlo v5"),
    "advit_bayes": ("advit", "dir", "bots/competitors/bayesian_exploiter", "Bayesian exploiter"),
    "advit_hydra": ("advit", "dir", "bots/competitors/adaptive_hydra", "adaptive frequency exploiter"),
    "advit_cfr28": ("advit", "dir", "bots/competitors/cfr_equity_v28", "CFR preflop + equity"),
    "advit_solver": ("advit", "dir", "bots/competitors/solver_hybrid", "solver-digest hybrid"),
    "tw_adaptive": ("tumbleweed", "dir", "field/elite/adaptive_exploiter", "elite field bot"),
    "tw_rangemc": ("tumbleweed", "dir", "field/elite/range_aware_mc", "elite field bot"),
    "tw_modeler": ("tumbleweed", "dir", "field/elite/opponent_modeler", "elite field bot"),
}

# Wider field (9 Dec): every other usable bot in those repos (practice opponents their
# authors built), for training-data diversity and leave-one-author-out tests.
# Left out: tumbleweed's deliberately broken bots, and advit's cfr_kmeans_router (pickle).
_FIELD = {
    "tumbleweed": ["bots/tumbleweed_q1", "field/elite/multistreet_planner"]
                  + [f"field/mid/{b}" for b in ("chart_aggressive", "chart_loose", "chart_passive", "chart_standard",
                                               "chart_tight", "llm_boilerplate_a", "llm_boilerplate_b",
                                               "llm_boilerplate_c", "pot_odds_loose", "pot_odds_tight")]
                  + [f"field/overfolders/of{i}" for i in range(1, 6)]
                  + [f"field/strong/{b}" for b in ("abstraction_tight", "mc_balanced", "mc_big_sizing", "mc_loose_lag",
                                                  "mc_small_ball", "mc_tight_tag", "solver_mixed", "solver_mixed_b")]
                  + [f"field/weak/{b}" for b in ("calling_station", "minraise_bot", "naive_aggressor", "random_action",
                                                "ultra_nit")],
    "advit": ["bots/competitors/cfr_lite", "bots/competitors/equity_balanced", "bots/competitors/equity_table",
              "bots/extra/cfr_opp_profiler", "bots/extra/cfr_variance_guard", "bots/extra/mc_equity", "bots/strong"],
    "gonfdcg": ["baselines/qualifier_top_proxy/final_mc", "baselines/qualifier_top_proxy/top_lag_reg",
                "baselines/qualifier_top_proxy/top_tag_reg", "baselines/simplebot", "bots/epsilonmc_v3",
                "bots/rangemc_v3"],
    "londrwus": [f"eval/opponents/{b}" for b in ("balanced_reg", "gto", "honest", "lag", "lag_3bettor", "maniac", "nit",
                                                 "polarized_barreler", "station", "sticky_calldown", "tag",
                                                 "trappy_passive", "value_tag")],
    "txnujk": ["bots/cfrbot", "bots/mybot"],
}
_PREFIX = {"tumbleweed": "tw", "advit": "advit", "gonfdcg": "gonfdcg", "londrwus": "londrwus", "txnujk": "txnujk"}
FIELD = []
for _key, _paths in _FIELD.items():
    for _p in _paths:
        _n = f"{_PREFIX[_key]}_{_p.rstrip('/').split('/')[-1]}"
        BOTS[_n] = (_key, "dir", _p, "practice / field bot")
        FIELD.append(_n)

# author of every bot (bots by the same author share code: hold out whole authors)
AUTHOR = {n: spec[0] for n, spec in BOTS.items()}

# Benchmark-only patches (old text, new text). The paired comparison needs every
# opponent to replay identically in the A run and the B run:
#  - advit_cfr28 creates an unseeded RNG -> seed it from the global `random` (seeded by the benchmark)
#  - advit_cfr28 / advit_hydra stop their (iteration-capped) Monte Carlo at a wall-clock
#    deadline that only bites on a loaded machine -> drop the deadline, i.e. play as on an idle machine
PATCHES = {
    "advit_cfr28": [("rng = 0.0, 0, random.Random()", "rng = 0.0, 0, random.Random(random.getrandbits(32))"),
                    ("analysis, time.time() + 1.5, active_opps", "analysis, None, active_opps")],
    "advit_hydra": [("deadline = t0 + 0.9", "deadline = t0 + 1e9")],
}
for _n in ("advit_equity_balanced", "advit_equity_table", "advit_mc_equity"):    # same code family as cfr28
    PATCHES[_n] = [("    rng = random.Random()\n", "    rng = random.Random(random.getrandbits(32))\n"),
                   ("deadline = start + 1.5", "deadline = start + 1e9")]

PACKAGE_SHIM = '''"""Shim: the real bot is the `bot` package beside this file (fetched by tools/fetch_opponents.py)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from bot.bot import decide as _impl  # noqa: E402


def decide(game_state):
    return _impl(game_state)
'''


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def fetch_repo(key):
    repo, sha = REPOS[key]
    d = SRC / key
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=d)
        git("remote", "add", "origin", f"https://github.com/{repo}", cwd=d)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=d, capture_output=True, text=True).stdout.strip()
    if head != sha:
        git("fetch", "-q", "--depth", "1", "origin", sha, cwd=d)
        git("checkout", "-q", "FETCH_HEAD", cwd=d)
    return d


def install(name, spec):
    key, how, path, _ = spec
    src = fetch_repo(key) / path
    dst = EXT / name
    shutil.rmtree(dst, ignore_errors=True)
    if how == "dir":
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    elif how == "file":
        dst.mkdir(parents=True)
        shutil.copy(src, dst / "bot.py")
    elif how == "zip":
        dst.mkdir(parents=True)
        with zipfile.ZipFile(src) as z:
            for m in z.namelist():
                if m.startswith("/") or ".." in Path(m).parts:
                    raise ValueError(f"unsafe path in zip: {m}")
            z.extractall(dst)
    elif how == "package":
        dst.mkdir(parents=True)
        shutil.copytree(src, dst / "bot", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(src.parent / "data", dst / "data")
        (dst / "entry.py").write_text(PACKAGE_SHIM)
    shutil.copy(fetch_repo(key) / "LICENSE", dst / "LICENSE")
    for old, new in PATCHES.get(name, []):
        f = dst / "bot.py"
        code = f.read_text()
        assert code.count(old) == 1, (name, old)
        f.write_text(code.replace(old, new))


def bot_path(name):
    d = EXT / name
    return str(d / ("entry.py" if (d / "entry.py").exists() else "bot.py"))


def main():
    names = sys.argv[1:] or list(BOTS)
    for n in names:
        install(n, BOTS[n])
        print(f"  {n:14s} <- {REPOS[BOTS[n][0]][0]} ({BOTS[n][3]})")
    print(f"{len(names)} bots in {EXT}")


if __name__ == "__main__":
    main()
