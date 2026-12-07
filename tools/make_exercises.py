"""Generate TODO versions of solution files: the bodies of the listed functions are
replaced by `raise NotImplementedError`, keeping signature + docstring.

  python tools/make_exercises.py oppnet          # only the listed exercise(s)
  python tools/make_exercises.py --all           # all of them (OVERWRITES your answers!)
"""
import argparse
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXERCISES = {
    "ex1": ("training/solutions/ex1_poker_math.py", "training/ex1_poker_math.py",
            ["pot_odds", "ev_call", "ev_bet", "bluff_breakeven", "mdf", "spr", "bb_per_100", "ci95",
             "matches_needed"]),
    "ex2": ("training/solutions/ex2_pytorch_basics.py", "training/ex2_pytorch_basics.py",
            ["grad_of_cube", "make_tensors", "PreflopNet.__init__", "PreflopNet.forward", "train_step",
             "evaluate_mae", "export_numpy", "numpy_forward"]),
    "ex3": ("training/solutions/ex3_reinforce_pushfold.py", "training/ex3_reinforce_pushfold.py",
            ["Policy.__init__", "Policy.forward", "reinforce_loss"]),
    "oppnet": ("pokerdl/solutions/oppnet_model.py", "pokerdl/oppnet_model.py",
               ["OpponentNet.encode_history", "OpponentNet.predict", "masked_cross_entropy",
                "np_encode_history", "np_action_probs"]),
}


def make(src_rel, dst_rel, targets):
    src = (ROOT / src_rel).read_text()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for f in node.body:
                if isinstance(f, ast.FunctionDef):
                    f.qual = f"{node.name}.{f.name}"
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and getattr(node, "qual", node.name) in targets:
            body = node.body
            has_doc = isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            start = body[1].lineno if has_doc else body[0].lineno
            spans.append((start, node.end_lineno, " " * body[0].col_offset, getattr(node, "qual", node.name)))
    for start, end, indent, q in sorted(spans, reverse=True):
        lines[start - 1:end] = [f'{indent}raise NotImplementedError("TODO: {q}")\n']
    header = f"# YOUR VERSION. Solution in {src_rel}: try on your own first!\n"
    (ROOT / dst_rel).write_text(header + "".join(lines))
    print(f"{dst_rel}: {len(spans)} TODOs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", choices=list(EXERCISES) + [[]])
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for name in (EXERCISES if a.all else a.names):
        make(*EXERCISES[name])
