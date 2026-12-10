"""
posttune_de.py - post-CGP constant tuning with Differential Evolution.

Takes final models from a ceggp run log or a bare expression string, and tunes
their numeric constants with DE - the challenger from the optimizer benchmark,
using the best configuration found by de_config_search.py
('currenttobest1bin') - against the loss "1 - mean IoU" (train split).

Multi-output datasets (e.g. 'dent' with 6 labels) are supported. New ceggp
logs contain one ``FINAL_MODEL`` JSON record per output with its exact
evaluated parameters; older logs fall back to the last complete block of
``>> <root> <expr>`` lines and use a seeded parameter vector when the original
constants were not recorded.

If an expression is one of the sensitivity_mask.json entries, only its
mask_high constants are tuned, inside their recommended `range` bounds,
starting from the recorded baseline (this is the benchmarked configuration).
Otherwise all constant slots are tuned in the full domain [0, 255]. If the
input log contains the evolved parameter vector, tuning starts from it;
otherwise it uses a seeded random vector.

Usage:
    python posttune_de.py results_test/dent/run_7.csv --budget 300
    python posttune_de.py "<expression string>" dent_Dent 42 300
    python posttune_de.py reports/studies/<id>/logs/dent_Dent__segmentation__pyegg__0.log

Arguments:
    input       : run log path or quoted expression string
    dataset     : optional dataset override (also available as --dataset)
    seed        : optional DE RNG seed (also available as --seed; default 42)
    budget      : loss evaluations per output (also available as --budget; default 300)
    --json-out  : optionally save tuned constants and before/after scores

A bare expression string is tuned against output label 1 (the only label of
single-output datasets).
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

import benchmark_optimizers as B
import ceggp
import de_config_search as dsc
import sensitivity as sens


def parse_log_models(path, expected_count=None):
    """Read final phenotype + exact evaluated parameter vector from a run log.

    New logs have explicit ``FINAL_MODEL`` JSON records. Older logs fall back
    to the last complete block of ``>> <root> <expr>`` lines; their original
    random constant vector was not recorded and must be reconstructed.
    """
    models, blocks, block = [], [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("FINAL_MODEL "):
                try:
                    models.append(json.loads(line[len("FINAL_MODEL "):]))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid FINAL_MODEL record in {path}") from exc
                continue
            if line.startswith(">> "):
                parts = line.split(maxsplit=2)
                if len(parts) == 3 and not parts[2].startswith("score:"):
                    block.append(parts[2])
                continue
            if block:
                blocks.append(block)
                block = []
    if block:
        blocks.append(block)
    if models:
        models.sort(key=lambda item: int(item.get("output", 0)))
        if expected_count is not None and len(models) != expected_count:
            raise ValueError(
                f"{path}: found {len(models)} FINAL_MODEL records, expected "
                f"{expected_count}"
            )
        return models

    if expected_count is not None:
        complete = [b for b in blocks if len(b) == expected_count]
        if not complete:
            raise ValueError(
                f"{path}: no complete expression block for "
                f"{expected_count} outputs"
            )
        block = complete[-1]
    elif blocks:
        block = blocks[-1]
    else:
        raise ValueError(f"no final model or '>> <root> <expr>' block in {path}")
    return [{"expr": expr, "params": None} for expr in block]


def parse_log_exprs(path):
    """Backward-compatible helper returning only expressions."""
    return [model["expr"] for model in parse_log_models(path)]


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
    if os.path.isdir(os.path.join("datasets", parent)):
        return parent
    # Study-runner logs are stored as <dataset>__<task>__<method>__<seed>.log.
    filename_dataset = os.path.basename(path).split("__", 1)[0]
    if os.path.isdir(os.path.join("datasets", filename_dataset)):
        return filename_dataset
    return sens.DATASET


def tune_one(expr_str, label, n_labels, base_dataset, seed, budget,
             train_split, test_split, initial_params=None):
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
    if initial_params is not None:
        base_full = list(map(int, initial_params))
        if len(base_full) != n_params:
            raise ValueError(
                f"output {label + 1}: logged {len(base_full)} constants, "
                f"expression has {n_params}"
            )
    elif known:
        base_full = list(map(int, known["baseline"]))
    else:
        base_full = [int(v) for v in rng.integers(0, 256, size=n_params)]
    if len(base_full) != n_params:
        raise ValueError(
            f"output {label + 1}: baseline has {len(base_full)} constants, "
            f"expression has {n_params}"
        )

    if known:
        ranges = known.get("range") or []
        high_mask = known.get("mask_high") or []
        dims = [
            j for j in range(min(n_params, len(high_mask), len(ranges)))
            if high_mask[j] and ranges[j] is not None
            and len(ranges[j]) == 2 and int(ranges[j][1]) > int(ranges[j][0])
        ]
        lo = [int(ranges[j][0]) for j in dims]
        hi = [int(ranges[j][1]) for j in dims]
        note = f"mask entry: tuning {len(dims)}/{n_params} high constants"
    else:
        dims = list(range(n_params))
        lo = [0] * n_params
        hi = [255] * n_params
        note = f"unknown expression: tuning all {n_params} constants in [0, 255]"
    x0 = [
        min(max(base_full[j], lo[d]), hi[d])
        for d, j in enumerate(dims)
    ]

    B._W["train"], B._W["test"] = train_split, test_split
    loss_before = sens._loss_on(expr, base_full, B._W["train"])
    test_before = sens._loss_on(expr, base_full, B._W["test"])
    tuned = list(base_full)
    n_evals = n_failed = violations = 0
    best_loss = loss_before
    wall = 0.0
    curve = []
    if dims and budget > 0:
        # objective/evaluation: same loss and penalty as the benchmark
        B.BUDGET = budget
        B._W["train"], B._W["test"] = train_split, test_split
        obj, st, curve = B.make_objective(expr, base_full, dims, lo, hi)
        t0 = time.time()
        try:
            dsc.run_de_cfg(obj, x0, lo, hi, seed, dsc.BEST_DE_CFG)
        except B.BudgetExceeded:
            pass
        wall = time.time() - t0
        n_evals, n_failed = st["n"], st["failed"]
        violations = st["violations"]
        # Never replace the incumbent with a worse candidate (e.g. if its
        # logged constants lie outside the sensitivity bounds and x0 clips).
        if st["best"] < loss_before and st["best_x"] is not None:
            best_loss = float(st["best"])
            for d, j in enumerate(dims):
                tuned[j] = st["best_x"][d]
    test_after = sens._loss_on(expr, tuned, B._W["test"])

    print(f"output {label + 1}/{n_labels}: {expr_str}")
    print(f"dataset:    {base_dataset}   ({note})")
    print(f"constants:  {base_full} -> {tuned}")
    print(f"train loss: {loss_before:.6f} -> {best_loss:.6f}")
    print(f"test  loss: {test_before:.6f} -> {test_after:.6f}")
    print(f"DE: seed={seed} budget={budget} evals={n_evals} "
          f"failed={n_failed} bound_violations={violations} "
          f"wall={wall:.1f}s")
    print()
    return {
        "dataset": base_dataset,
        "output": label,
        "expression": expr_str,
        "constants_before": base_full,
        "constants_after": tuned,
        "train_loss_before": float(loss_before),
        "train_loss_after": float(best_loss),
        "test_loss_before": float(test_before),
        "test_loss_after": float(test_after),
        "seed": seed,
        "budget": budget,
        "evals": int(n_evals),
        "note": note,
        "curve": [[int(step), float(loss)] for step, loss in curve],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="run log path or quoted expression")
    parser.add_argument("legacy_dataset", nargs="?")
    parser.add_argument("legacy_seed", nargs="?", type=int)
    parser.add_argument("legacy_budget", nargs="?", type=int)
    parser.add_argument("--dataset", dest="dataset")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--json-out")
    parser.add_argument(
        "--csv-out",
        help="write a tuning summary CSV and companion per-evaluation history CSV",
    )
    args = parser.parse_args()
    arg = args.input
    is_log = os.path.isfile(arg)
    if not is_log and arg.endswith((".csv", ".log", ".txt")):
        raise SystemExit(f"run log not found: {arg}")
    dataset = args.dataset or args.legacy_dataset or (
        infer_dataset(arg) if is_log else sens.DATASET
    )
    seed = args.seed if args.seed is not None else (
        args.legacy_seed if args.legacy_seed is not None else B.MASTER_SEED
    )
    budget = args.budget if args.budget is not None else (
        args.legacy_budget if args.legacy_budget is not None else B.BUDGET
    )
    if budget < 1:
        parser.error("--budget must be positive")
    train_all, test_all = load_splits(dataset)
    if is_log:
        models = parse_log_models(arg, expected_count=len(train_all))
    else:
        models = [{"expr": arg, "params": None}]
    if len(models) > len(train_all):
        raise SystemExit(f"{arg}: too many outputs for dataset {dataset!r}")

    results = []
    for label, model in enumerate(models):
        result = tune_one(
            model["expr"], label, len(models), dataset, seed, budget,
            train_all[label], test_all[label], model.get("params"),
        )
        result["source_run"] = os.path.basename(arg)
        results.append(result)
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(results, fh, indent=2)
    if args.csv_out:
        write_tuning_csvs(results, args.csv_out)


def write_tuning_csvs(results, summary_path):
    fields = [
        "dataset", "source_run", "output", "expression",
        "constants_before", "constants_after",
        "train_loss_before", "train_loss_after", "test_loss_before",
        "test_loss_after", "seed", "budget", "evals", "note",
    ]
    with open(summary_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({
                key: json.dumps(result[key]) if key.startswith("constants_")
                else result[key]
                for key in fields
            })
    base, ext = os.path.splitext(summary_path)
    convergence_path = f"{base}_convergence{ext or '.csv'}"
    with open(convergence_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["output", "evaluation", "best_train_loss"])
        for result in results:
            writer.writerows(
                [result["output"], step, loss]
                for step, loss in result["curve"]
            )
    return convergence_path


if __name__ == "__main__":
    main()
