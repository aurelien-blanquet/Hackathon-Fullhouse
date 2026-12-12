"""
Long, resumable paired benchmark (A vs B) for a local multi-core machine, e.g. v2 vs v1 overnight.

  python scripts/long_bench.py bots/v2/bot.py bots/v1/bot.py --hours 8
  python scripts/long_bench.py bots/v2/bot.py bots/v1/bot.py --matches 1000 --pools final qualifier unseen
  python scripts/long_bench.py --report results/v2_vs_v1.jsonl          # summary of a (running) file

Same paired matches as scripts/compare.py (identical cards, seats, opponents and opponent RNG for A
and B; match k of a pool is exactly the match compare.py plays with the same --seed0), but:
  - every finished pair is appended to a JSONL file at once: stop with Ctrl-C at any time and
    re-run the same command to resume (pairs already in the file are skipped);
  - pools are interleaved round-robin, so a time budget (--hours) still gives balanced pools;
  - a running estimate is printed every --every pairs; --target stops once every pool's 95%
    half-width is below that many bb/match;
  - on macOS it runs under `caffeinate` so the Mac does not sleep mid-run.

A match is winner-take-all in practice (stacks carry over, it ends when one bot has all chips),
so per-match results are close to {-100, +500} bb and the A - B difference to {-600, 0, +600}.
The report therefore adds table wins / busts per bot and a sign test on the non-tied pairs.
"""
import argparse
import json
import math
import os
import queue
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.compare import _job, stats  # noqa: E402

POOLS = ["mixed", "final", "qualifier", "population", "heldout", "unseen"]


def _run(args):
    pool, k, job = args
    t = time.time()
    try:
        r = _job(job)
    except Exception as e:                                     # one broken match must not kill an 8 h run
        return {"pool": pool, "k": k, "error": f"{type(e).__name__}: {e}"}
    ra, rb, ea, eb, ta, opps, la, lb, kind = r
    return {"pool": pool, "k": k, "table": kind, "opponents": opps, "a_raw": ra, "b_raw": rb,
            "a_adj": la, "b_adj": lb, "a_err": ea, "b_err": eb, "secs": round(time.time() - t, 2)}


def load(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sign_test_p(wins, losses):
    """Two-sided exact binomial p-value for wins vs losses under p = 1/2 (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def report(rows, name_a="A", name_b="B"):
    ok = [r for r in rows if "error" not in r]
    bad = len(rows) - len(ok)
    lines = []
    if not ok:
        return "no finished pairs yet"
    groups = {}
    for r in ok:
        groups.setdefault(r["pool"], []).append(r)
    if len(groups) > 1:
        groups["ALL"] = ok
    lines.append(f"  {'pool':10s} {'n':>5s} {'A - B (luck-adj)':>22s} {name_a + ' bb/m':>10s} {name_b + ' bb/m':>10s}"
                 f" {'A>B':>5s} {'A<B':>5s} {'tie':>5s} {'sign p':>7s}  {'A wins/busts':>13s} {'B wins/busts':>13s}")
    for pool, rs in groups.items():
        m, h = stats([r["a_adj"] - r["b_adj"] for r in rs]) if len(rs) > 1 else (rs[0]["a_adj"] - rs[0]["b_adj"], float("nan"))
        ma = sum(r["a_adj"] for r in rs) / len(rs)
        mb = sum(r["b_adj"] for r in rs) / len(rs)
        w = sum(r["a_raw"] > r["b_raw"] for r in rs)
        lo = sum(r["a_raw"] < r["b_raw"] for r in rs)
        tie = len(rs) - w - lo
        aw = sum(r["a_raw"] >= 499 for r in rs)
        ab = sum(r["a_raw"] <= -99.99 for r in rs)
        bw = sum(r["b_raw"] >= 499 for r in rs)
        bb = sum(r["b_raw"] <= -99.99 for r in rs)
        lines.append(f"  {pool:10s} {len(rs):5d} {m:+10.1f} ± {h:7.1f}    {ma:+10.1f} {mb:+10.1f}"
                     f" {w:5d} {lo:5d} {tie:5d} {sign_test_p(w, lo):7.3f}  {aw:6d}/{ab:<6d} {bw:6d}/{bb:<6d}")
    if bad:
        lines.append(f"  {bad} pairs failed with an exception (see 'error' in the file)")
    errs = sum(r["a_err"] for r in ok), sum(r["b_err"] for r in ok)
    if any(errs):
        lines.append(f"  bot exceptions (auto-folds): A {errs[0]}, B {errs[1]}")
    return "\n".join(lines)


def half_widths(rows):
    by = {}
    for r in rows:
        if "error" not in r:
            by.setdefault(r["pool"], []).append(r["a_adj"] - r["b_adj"])
    return {p: stats(xs)[1] for p, xs in by.items() if len(xs) > 1}


def main():
    # same fixed hash seed as compare.py (set iteration order inside some bots), and keep the Mac awake
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    if sys.platform == "darwin" and "--report" not in sys.argv and not os.environ.get("LONG_BENCH_AWAKE"):
        caf = shutil.which("caffeinate")
        if caf:
            os.environ["LONG_BENCH_AWAKE"] = "1"
            os.execv(caf, [caf, "-is", sys.executable] + sys.argv)

    ap = argparse.ArgumentParser()
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--pools", nargs="+", default=["final", "qualifier", "unseen"], choices=POOLS)
    ap.add_argument("--matches", type=int, default=2000, help="max paired matches per pool")
    ap.add_argument("--hours", type=float, help="stop starting new pairs after this many hours")
    ap.add_argument("--target", type=float, help="stop when every pool's 95%% half-width < this (bb/match)")
    ap.add_argument("--hands", type=int, default=400)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed0", type=int, default=50_000)
    ap.add_argument("--every", type=int, default=50, help="print running results every N pairs")
    ap.add_argument("--out", help="JSONL results file (default results/<A>_vs_<B>.jsonl)")
    ap.add_argument("--report", metavar="FILE", help="only print the summary of an existing results file")
    x = ap.parse_args()

    if x.report:
        print(report(load(Path(x.report))))
        return
    if not (x.a and x.b):
        ap.error("give the two bots A and B (or --report FILE)")
    name_a, name_b = Path(x.a).parent.name, Path(x.b).parent.name
    out = Path(x.out or ROOT / "results" / f"{name_a}_vs_{name_b}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    if any(p != "population" for p in x.pools):
        from pokerdl.pool import available
        available()

    rows = load(out)
    done = {(r["pool"], r["k"]) for r in rows if "error" not in r}
    rows = [r for r in rows if "error" not in r]               # failed pairs are retried on resume
    meta = {"a": x.a, "b": x.b, "hands": x.hands, "seed0": x.seed0}
    meta_path = out.with_suffix(".meta.json")
    if meta_path.exists() and rows:
        old = json.loads(meta_path.read_text())
        if old != meta:
            raise SystemExit(f"{out} was made with {old}, not {meta}: use another --out")
    meta_path.write_text(json.dumps(meta))

    # round-robin over pools so that a time budget gives every pool the same number of pairs
    jobs = [(p, k, (x.a, x.b, k, x.hands, x.seed0, p))
            for k in range(x.matches) for p in x.pools if (p, k) not in done]
    print(f"{name_a} vs {name_b}: pools {x.pools}, up to {x.matches} pairs each, {x.workers} workers, "
          f"{len(done)} pairs already in {out}, {len(jobs)} to go"
          + (f", budget {x.hours} h" if x.hours else "") + (f", target ±{x.target}" if x.target else ""),
          flush=True)
    if rows:
        print(report(rows, name_a, name_b), flush=True)

    t0 = time.time()
    deadline = t0 + x.hours * 3600 if x.hours else None
    new = 0
    stop_reason = "all pairs done"
    results = queue.Queue()
    pending = 0
    it = iter(jobs)

    def submit(pool):
        # at most 2 pairs per worker in flight, so the deadline / target stop new pairs promptly
        nonlocal pending
        while pending < 2 * x.workers and not (deadline and time.time() > deadline):
            j = next(it, None)
            if j is None:
                return
            pool.apply_async(_run, (j,), callback=results.put,
                             error_callback=lambda e, j=j: results.put({"pool": j[0], "k": j[1], "error": repr(e)}))
            pending += 1

    pool = Pool(x.workers, maxtasksperchild=25)
    try:
        with out.open("a") as f:
            submit(pool)
            while pending:
                r = results.get()
                pending -= 1
                f.write(json.dumps(r) + "\n")
                f.flush()
                if "error" in r:
                    print(f"  pair {r['pool']}/{r['k']} failed: {r['error']}", flush=True)
                else:
                    rows.append(r)
                    new += 1
                    if new % x.every == 0:
                        el = time.time() - t0
                        print(f"\n[{time.strftime('%H:%M')}] {new} new pairs in {el / 60:.0f} min "
                              f"({el / new:.1f} s/pair)", flush=True)
                        print(report(rows, name_a, name_b), flush=True)
                    if x.target:
                        hw = half_widths(rows)
                        if len(hw) == len(x.pools) and max(hw.values()) < x.target:
                            stop_reason = f"target ±{x.target} reached"
                            break
                submit(pool)
            else:
                if deadline and time.time() > deadline:
                    stop_reason = f"time budget {x.hours} h used"
    except KeyboardInterrupt:
        stop_reason = "interrupted (re-run the same command to resume)"
    finally:
        pool.terminate()
        pool.join()

    el = time.time() - t0
    print(f"\n=== {name_a} vs {name_b}: {stop_reason}. {new} new pairs in {el / 3600:.2f} h, "
          f"{len(rows)} in {out} ===")
    print(report(rows, name_a, name_b))


if __name__ == "__main__":
    main()
