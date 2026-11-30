"""Pre-submission check without executing the downloaded validator:
static rules (forbidden imports / substrings, copied from validator.py) + runs
decide() on the validator's TEST_STATES (parsed with ast.literal_eval) + latency."""
import ast, sys, time, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
VAL = Path(sys.argv[2])
tree = ast.parse(VAL.read_text())
consts = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("FORBIDDEN_MODULES", "FORBIDDEN_CALL_PATTERNS", "TEST_STATES"):
        consts[node.targets[0].id] = ast.literal_eval(node.value)
src = Path(sys.argv[1]).read_text()
bad = [m for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Import, ast.ImportFrom))
       for m in ([a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else [(n.module or "").split(".")[0]])
       if m in consts["FORBIDDEN_MODULES"]]
pat = [p for p in consts["FORBIDDEN_CALL_PATTERNS"] if p in src]
print("forbidden imports:", bad or "none", "| forbidden patterns:", pat or "none")
from pokerdl.sim import load_bot
decide = load_bot(sys.argv[1])
for t in consts["TEST_STATES"]:
    t0 = time.perf_counter(); a = decide(dict(t["state"])); dt = (time.perf_counter() - t0) * 1000
    print(f"  {t['name']:32s} -> {a}  ({dt:.1f} ms)")
