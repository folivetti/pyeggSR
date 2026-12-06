"""
posttune_de.py - post-CGP constant tuning with Differential Evolution.

Takes the final expressions of a ceggp run (a run log printed by ceggp.py) or
a bare expression string, and tunes their numeric constants with DE - the
challenger from the optimizer benchmark, using the best configuration found
by de_config_search.py ('currenttobest1bin') - against the loss "1 - mean IoU"
(train split).

Multi-output datasets (e.g. 'dent' with 6 labels) are supported: ceggp prints
every improvement as a block of one '>> <root> <expr>' line per output label
(in label order), and this script tunes the final expression of EVERY output,
each against its own label mask.

If an expression is one of the sensitivity_mask.json entries, only its
mask_high constants are tuned, inside their recommended `range` bounds,
starting from the recorded baseline (this is the benchmarked configuration).
Otherwise all constant slots are tuned in the full domain [0, 255] starting
from a seeded random vector (mirroring ceggp.calc_score; run logs do not store
the constants CGP used).

Usage:
    /usr/local/anaconda3/bin/python3 posttune_de.py results_test/dent/run_7.csv
    /usr/local/anaconda3/bin/python3 posttune_de.py "<expression string>" [dataset] [seed] [budget]

Arguments:
    log-or-expr : run log path or expression string (required)
    dataset     : dataset directory under datasets/ (default: inferred from
                  the log path, else "dent_Dent")
    seed        : random seed for the DE start point/RNG (default: 42)
    budget      : loss evaluations per output (default: 300)

A bare expression string is tuned against output label 1 (the only label of
single-output datasets).
"""

import json
import os
import sys
import time

import numpy as np

import benchmark_optimizers as B
import ceggp
import de_config_search as dsc
import sensitivity as sens


def parse_log_exprs(path):
    """Final expression per output label of a ceggp run log.

    ceggp prints every improvement as a block of n_outputs '>> <root> <expr>'
    lines in output-label order, so the k-th line of the last block is the
    final expression of label k.
    """
    final, block = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">> "):
                parts = line.split(maxsplit=2)
                if len(parts) == 3 and not parts[2].startswith("score:"):
                    block.append(parts[2])
                continue
            if block:
                final, block = block, []
    if block:
        final = block
    if not final:
        raise SystemExit(f"no '>> <root> <expr>' line found in {path}")
    return final


def load_splits(dataset):
    """(train, test) (channels, target) pairs for every output label."""
    imgs, masks, test_imgs, test_masks, n_outputs = ceggp.load_datasets(dataset)
    train = [[(ch, masks[k][i]) for i, ch in enumerate(imgs)]
             for k in range(n_outputs)]
    test = [[(ch, test_masks[k][i]) for i, ch in enumerate(test_imgs)]
            for k in range(n_outputs)]
    return train, test


def infer_dataset(path):
    parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return parent if os.path.isdir(os.path.join("datasets", parent)) else sens.DATASET


def tune_one(expr_str, label, n_labels, base_dataset, seed, budget,
             train_split, test_split):
    expr = sens.parse_expr(expr_str)
    n_params = ceggp.count_expr_params(expr)

    # tuning setup: sensitivity mask if the expression is known, else full domain
    known = None
    if os.path.exists(B.MASK_PATH):
        with open(B.MASK_PATH) as fh:
            mask = json.load(fh)
        known = next(
            (e for e in mask.get("expressions", {}).values()
             if e.get("expr_str") == expr_str), None
        )
    rng = np.random.default_rng(seed)
    if known:
        base_full = list(known["baseline"])
        dims = [j for j, h in enumerate(known["mask_high"])
                if h and known["range"][j] and known["range"][j][1] > known["range"][j][0]]
        lo = [int(known["range"][j][0]) for j in dims]
        hi = [int(known["range"][j][1]) for j in dims]
        note = f"mask entry: {len(dims)}/{n_params} high constants in range bounds"
    else:
        base_full = [int(v) for v in rng.integers(0, 256, size=n_params)]
        dims = list(range(n_params))
        lo = [0] * n_params
        hi = [255] * n_params
        note = f"unknown expression: all {n_params} constants in [0, 255]"
    x0 = [base_full[j] for j in dims]

    # objective/evaluation: same loss and penalty as the benchmark
    B.BUDGET = budget
    B._W["train"], B._W["test"] = train_split, test_split
    obj, st, _curve = B.make_objective(expr, base_full, dims, lo, hi)

    loss_before = sens._loss_on(expr, base_full, B._W["train"])
    test_before = sens._loss_on(expr, base_full, B._W["test"])
    t0 = time.time()
    try:
        dsc.run_de_cfg(obj, x0, lo, hi, seed, dsc.BEST_DE_CFG)
    except B.BudgetExceeded:
        pass
    wall = time.time() - t0

    tuned = list(base_full)
    if st["best_x"] is not None:
        for d, j in enumerate(dims):
            tuned[j] = st["best_x"][d]
    test_after = sens._loss_on(expr, tuned, B._W["test"])

    print(f"output {label + 1}/{n_labels}: {expr_str}")
    print(f"dataset:    {base_dataset}   ({note})")
    print(f"constants:  {base_full} -> {tuned}")
    print(f"train loss: {loss_before:.6f} -> {st['best']:.6f}")
    print(f"test  loss: {test_before:.6f} -> {test_after:.6f}")
    print(f"DE: seed={seed} budget={budget} evals={st['n']} "
          f"failed={st['failed']} bound_violations={st['violations']} "
          f"wall={wall:.1f}s")
    print()


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    arg = sys.argv[1]
    looks_like_path = ("/" in arg or os.sep in arg
                       or arg.endswith((".csv", ".log", ".txt")))
    if os.path.exists(arg):
        expr_strs = parse_log_exprs(arg)
        dataset = infer_dataset(arg)
    elif looks_like_path:
        # a path-looking argument must never be parsed as an expression:
        # "a/b/c.csv" is valid Python division and fails confusingly.
        raise SystemExit(
            f"posttune_de.py: run log not found: {arg}\n"
            "Generate one first, e.g.:\n"
            "    ./run_ceggp.sh <seed> <seed> <dataset> [rules] [evals]\n"
            "(the final expressions are the last '>> <root> <expr>' block of "
            "the log),\nor pass an expression string instead of a path."
        )
    else:
        expr_strs = [arg]
        dataset = sens.DATASET
    if len(sys.argv) > 2:
        dataset = sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else B.MASTER_SEED
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else B.BUDGET

    train_all, test_all = load_splits(dataset)
    for label, expr_str in enumerate(expr_strs):
        if label >= len(train_all):
            raise SystemExit(
                f"{arg}: {len(expr_strs)} final expressions but dataset "
                f"'{dataset}' has {len(train_all)} labels")
        tune_one(expr_str, label, len(expr_strs), dataset, seed, budget,
                 train_all[min(label, len(train_all) - 1)],
                 test_all[min(label, len(test_all) - 1)])


if __name__ == "__main__":
    main()
