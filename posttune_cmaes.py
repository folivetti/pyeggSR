#!/usr/bin/env python3
"""Post-tune a FINAL_MODEL expression's constants with CMA-ES.

Run-file parsing, sensitivity bounds, and train/test splits match
``posttune_de.py``. CMA-ES minimizes the same ``1 - mean IoU`` training loss.

Examples:
    python posttune_cmaes.py results_test/melanoma/run_1.csv --budget 300
    python posttune_cmaes.py results_test/melanoma/run_1.csv --budget 300 \
        --seed 42 --json-out results_test/melanoma/run_1_cmaes.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Any

import numpy as np

import benchmark_optimizers as B
import ceggp
import posttune_de as shared
import sensitivity as sens


def tune_one(
    expr_str: str,
    output_index: int,
    output_count: int,
    dataset: str,
    seed: int,
    budget: int,
    train_split: list,
    test_split: list,
    initial_params: list[int] | None = None,
) -> dict[str, Any]:
    expr = sens.parse_expr(expr_str)
    n_params = ceggp.count_expr_params(expr)

    known = None
    if os.path.exists(B.MASK_PATH):
        with open(B.MASK_PATH) as fh:
            mask = json.load(fh)
        known = next(
            (entry for entry in mask.get("expressions", {}).values()
             if entry.get("expr_str") == expr_str),
            None,
        )

    rng = np.random.default_rng(seed)
    if initial_params is not None:
        base_params = list(map(int, initial_params))
        if len(base_params) != n_params:
            raise ValueError(
                f"output {output_index + 1}: logged {len(base_params)} "
                f"constants, expression has {n_params}"
            )
    elif known:
        base_params = list(map(int, known["baseline"]))
    else:
        base_params = [
            int(value) for value in rng.integers(0, 256, size=n_params)
        ]
    if len(base_params) != n_params:
        raise ValueError(
            f"output {output_index + 1}: baseline has {len(base_params)} "
            f"constants, expression has {n_params}"
        )

    if known:
        ranges = known.get("range") or []
        high_mask = known.get("mask_high") or []
        dimensions = [
            j for j in range(min(n_params, len(high_mask), len(ranges)))
            if high_mask[j] and ranges[j] is not None
            and len(ranges[j]) == 2 and int(ranges[j][1]) > int(ranges[j][0])
        ]
        lower = [int(ranges[j][0]) for j in dimensions]
        upper = [int(ranges[j][1]) for j in dimensions]
        note = f"mask entry: tuning {len(dimensions)}/{n_params} high constants"
    else:
        dimensions = list(range(n_params))
        lower = [0] * n_params
        upper = [255] * n_params
        note = f"unknown expression: tuning all {n_params} constants in [0, 255]"

    initial = [
        min(max(base_params[j], lower[d]), upper[d])
        for d, j in enumerate(dimensions)
    ]
    B._W["train"], B._W["test"] = train_split, test_split
    train_loss_before = sens._loss_on(expr, base_params, B._W["train"])
    test_loss_before = sens._loss_on(expr, base_params, B._W["test"])
    tuned_params = list(base_params)
    train_loss_after = train_loss_before
    curve: list[list[float | int]] = []
    n_evals = n_failed = bound_violations = 0
    wall_s = 0.0

    if dimensions and budget > 0:
        B.BUDGET = budget
        B._W["train"], B._W["test"] = train_split, test_split
        objective, state, curve = B.make_objective(
            expr, base_params, dimensions, lower, upper
        )
        started = time.perf_counter()
        try:
            B.run_cmaes(objective, initial, lower, upper, seed)
        except B.BudgetExceeded:
            pass
        wall_s = time.perf_counter() - started
        n_evals = int(state["n"])
        n_failed = int(state["failed"])
        bound_violations = int(state["violations"])
        if state["best"] < train_loss_before and state["best_x"] is not None:
            train_loss_after = float(state["best"])
            for d, parameter_index in enumerate(dimensions):
                tuned_params[parameter_index] = int(state["best_x"][d])

    test_loss_after = sens._loss_on(expr, tuned_params, B._W["test"])
    print(f"output {output_index + 1}/{output_count}: {expr_str}")
    print(f"dataset:    {dataset} ({note})")
    print(f"constants:  {base_params} -> {tuned_params}")
    print(f"train loss: {train_loss_before:.6f} -> {train_loss_after:.6f}")
    print(f"test  loss: {test_loss_before:.6f} -> {test_loss_after:.6f}")
    print(
        f"CMA-ES: seed={seed} budget={budget} evals={n_evals} "
        f"failed={n_failed} bound_violations={bound_violations} "
        f"wall={wall_s:.1f}s"
    )
    print()
    return {
        "optimizer": "cmaes",
        "dataset": dataset,
        "output": output_index,
        "expression": expr_str,
        "constants_before": base_params,
        "constants_after": tuned_params,
        "train_loss_before": float(train_loss_before),
        "train_loss_after": float(train_loss_after),
        "train_fitness_before": float(1.0 - train_loss_before),
        "train_fitness_after": float(1.0 - train_loss_after),
        "test_loss_before": float(test_loss_before),
        "test_loss_after": float(test_loss_after),
        "test_fitness_before": float(1.0 - test_loss_before),
        "test_fitness_after": float(1.0 - test_loss_after),
        "seed": seed,
        "budget": budget,
        "evals": n_evals,
        "failed": n_failed,
        "bound_violations": bound_violations,
        "wall_s": wall_s,
        "note": note,
        "curve": [[int(step), float(loss)] for step, loss in curve],
    }


def write_csv(results: list[dict[str, Any]], path: str) -> str:
    fields = [
        "optimizer", "dataset", "source_run", "output", "expression",
        "constants_before", "constants_after",
        "train_loss_before", "train_loss_after",
        "train_fitness_before", "train_fitness_after",
        "test_loss_before", "test_loss_after",
        "test_fitness_before", "test_fitness_after",
        "seed", "budget", "evals", "failed", "bound_violations",
        "wall_s", "note",
    ]
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({
                key: json.dumps(result[key]) if key.startswith("constants_")
                else result[key]
                for key in fields
            })

    base, ext = os.path.splitext(path)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="run log path or quoted expression")
    parser.add_argument("legacy_dataset", nargs="?")
    parser.add_argument("legacy_seed", nargs="?", type=int)
    parser.add_argument("legacy_budget", nargs="?", type=int)
    parser.add_argument("--dataset")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--json-out")
    parser.add_argument("--csv-out")
    args = parser.parse_args()

    input_path = args.input
    is_log = os.path.isfile(input_path)
    if not is_log and input_path.endswith((".csv", ".log", ".txt")):
        parser.error(f"run log not found: {input_path}")
    dataset = args.dataset or args.legacy_dataset or (
        shared.infer_dataset(input_path) if is_log else sens.DATASET
    )
    seed = (
        args.seed if args.seed is not None
        else args.legacy_seed if args.legacy_seed is not None
        else B.MASTER_SEED
    )
    budget = (
        args.budget if args.budget is not None
        else args.legacy_budget if args.legacy_budget is not None
        else B.BUDGET
    )
    if budget < 1:
        parser.error("--budget must be positive")

    train_all, test_all = shared.load_splits(dataset)
    if is_log:
        models = shared.parse_log_models(input_path, expected_count=len(train_all))
    else:
        models = [{"expr": input_path, "params": None}]
    if len(models) > len(train_all):
        parser.error(f"{input_path}: too many outputs for dataset {dataset!r}")

    results = []
    for label, model in enumerate(models):
        result = tune_one(
            model["expr"], label, len(models), dataset, seed, budget,
            train_all[label], test_all[label], model.get("params"),
        )
        result["source_run"] = os.path.basename(input_path)
        results.append(result)

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(results, fh, indent=2)
    if args.csv_out:
        curve_path = write_csv(results, args.csv_out)
        print(f"CMA-ES summary CSV: {args.csv_out}")
        print(f"CMA-ES convergence CSV: {curve_path}")


if __name__ == "__main__":
    main()
