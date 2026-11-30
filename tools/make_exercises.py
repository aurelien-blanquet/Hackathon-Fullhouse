"""Generate training/exN_*.py (with TODOs) from training/solutions/exN_*.py.
The bodies of the listed functions are replaced by `raise NotImplementedError`,
keeping signature + docstring. Re-run after editing a solution."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TODO = {
    "ex1_poker_math.py": ["pot_odds", "ev_call", "ev_bet", "bluff_breakeven", "mdf", "spr",
                          "bb_per_100", "ci95", "matches_needed"],
    "ex2_pytorch_basics.py": ["grad_of_cube", "make_tensors", "PreflopNet.__init__",
                              "PreflopNet.forward", "train_step", "evaluate_mae",
                              "export_numpy", "numpy_forward"],
    "ex3_reinforce_pushfold.py": ["Policy.__init__", "Policy.forward", "reinforce_loss"],
}

for fname, targets in TODO.items():
    src = (ROOT / "training" / "solutions" / fname).read_text()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for f in node.body:
                if isinstance(f, ast.FunctionDef):
                    f.qual = f"{node.name}.{f.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            q = getattr(node, "qual", node.name)
            if q in targets:
                body = node.body
                start = body[1].lineno if (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)) else body[0].lineno
                indent = " " * body[0].col_offset
                if len(body) == 1 or start == body[0].lineno and body[0] is not body[-1] and False:
                    pass
                spans.append((start, node.end_lineno, indent, q))
    for start, end, indent, q in sorted(spans, reverse=True):
        lines[start - 1:end] = [f'{indent}raise NotImplementedError("TODO: {q}")\n']
    out = "".join(lines).replace("Run:  python training/", "Run:  python training/")
    header = "# Solution in training/solutions/" + fname + " — try on your own first!\n"
    (ROOT / "training" / fname).write_text(header + out)
    print(f"{fname}: {len(spans)} TODOs")
