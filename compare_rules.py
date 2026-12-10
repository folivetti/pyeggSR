#!/usr/bin/env python3
"""Controlled CGP-grammar benchmark with and without exact rewrite saturation.

This harness samples reproducible CGP genomes rather than changing the
project's evolutionary algorithm. It measures candidate normalization,
fitness-cache reuse, saturation overhead, and output preservation on the
selected dataset. Parameters are fixed per seed so an equivalence-cache hit
has identical evaluator context.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

import evaluate as ev
from db import DataBase, ematch, getBest, runEqSat
from egraph import EGraph, expr_to_egraph
from expr import *
from readimage import _read_inputs, _read_mask
from rules_image import APPROX_RULES, EXACT_RULES


def load_benchmark_images(dataset: str, count: int):
    manifest = Path("datasets") / dataset / "dataset.csv"
    frame = pd.read_csv(manifest, sep=";")
    labels = [column for column in frame.columns
              if column.lower().startswith("label")]
    if not labels:
        raise ValueError(f"{manifest} has no label columns")
    frame = frame.loc[frame["set"] == "training"].head(count)
    if frame.empty:
        raise ValueError(f"{manifest} has no training rows")
    items = []
    for _, row in frame.iterrows():
        path = str(row["input"])
        images, shape = _read_inputs(str(manifest.parent / path))
        target = _read_mask(
            str(manifest.parent / str(row[labels[0]])),
            shape,
        )
        items.append((images, target, str(row["input"])))
    return items


def sample_graph(seed: int, n_nodes: int) -> tuple[EGraph, int]:
    rng = random.Random(seed)
    _, operators = get_terminals_and_operators(Expr)
    graph = EGraph()
    available = [graph.add(Var(i)) for i in range(6)]
    for _ in range(n_nodes):
        op = rng.choice(operators)
        child_ids = [rng.choice(available) for _ in fields(op)]
        node = op(
            **{
                field.name: child
                for field, child in zip(fields(op), child_ids)
            }
        )
        available.append(graph.add(node))
    return graph, available[-1]


def fitness_expression(expr, params, images):
    graph = EGraph()
    root = expr_to_egraph(expr, graph)
    scores = []
    outputs = []
    for channels, target, _name in images:
        result, _ = ev.evaluate_egraph(
            root,
            graph,
            list(params),
            {i: image for i, image in enumerate(channels)},
            False,
        )
        result = np.asarray(result).copy()
        outputs.append(result.copy())
        scores.append(ev.compute_iou(target.copy(), result))
    return float(np.mean(scores)), outputs


def evaluate_candidate(mode, graph, root, params, images, cache, hit_counts):
    before_nodes = len(graph.hashcon)
    before_classes = len(graph.map_class)
    baseline_expression = getBest(costFun, graph, graph.find(root))[1]
    saturation_seconds = 0.0
    verification_seconds = 0.0
    active_rules = []
    if mode != "none":
        start = time.perf_counter()
        rules = EXACT_RULES
        if mode == "exact+approx":
            rules = EXACT_RULES + APPROX_RULES
        match_db = DataBase(graph)
        for rule in rules:
            hits = len(ematch(match_db, rule.source))
            if hits:
                rule_name = showTree(rule.source)
                active_rules.append((rule_name, hits))
                hit_counts[rule_name] = hit_counts.get(rule_name, 0) + hits
        runEqSat(graph, {}, rules)
        saturation_seconds = time.perf_counter() - start

    canonical_root = graph.find(root)
    expression = getBest(costFun, graph, canonical_root)[1]
    key = showTree(expression)
    if mode != "none":
        verify_start = time.perf_counter()
        _baseline_score, baseline_outputs = fitness_expression(
            baseline_expression, params, images
        )
        _candidate_score, candidate_outputs = fitness_expression(
            expression, params, images
        )
        verification_seconds = time.perf_counter() - verify_start
        if any(
            left.shape != right.shape or not np.array_equal(left, right)
            for left, right in zip(baseline_outputs, candidate_outputs)
        ):
            raise AssertionError(
                f"exact saturation changed phenotype: "
                f"{showTree(baseline_expression)} -> {key}"
            )
    if key in cache:
        score, outputs = cache[key]
        cache_hit = True
    else:
        score, outputs = fitness_expression(expression, params, images)
        cache[key] = (score, outputs)
        cache_hit = False

    return {
        "score": score,
        "outputs": outputs,
        "expression": expression,
        "key": key,
        "saturation_seconds": saturation_seconds,
        "verification_seconds": verification_seconds,
        "before_nodes": before_nodes,
        "after_nodes": len(graph.hashcon),
        "before_classes": before_classes,
        "after_classes": len(graph.map_class),
        "cache_hit": cache_hit,
        "rule_hits": active_rules,
    }


def run_fixed(mode, seeds, generations, population, nodes, images):
    records = []
    seed_summaries = {}
    total_rule_hits = {}
    for seed in seeds:
        params_rng = np.random.default_rng(seed ^ 0x5EED)
        params = params_rng.integers(0, 255, 128).tolist()
        cache = {}
        best = 0.0
        sat_total = 0.0
        candidate_count = 0
        actual_fitness_evals = 0
        avoided = 0
        verification_seconds = 0.0
        total_nodes_before = total_nodes_after = 0
        total_classes_before = total_classes_after = 0
        for generation in range(generations):
            gen_best = best
            gen_start = time.perf_counter()
            gen_candidates = []
            for individual in range(population):
                genome_seed = seed * 1_000_003 + generation * 10_007 + individual
                graph, root = sample_graph(genome_seed, nodes)
                result = evaluate_candidate(
                    mode, graph, root, params, images, cache, total_rule_hits
                )
                candidate_count += 1
                sat_total += result["saturation_seconds"]
                verification_seconds += result["verification_seconds"]
                total_nodes_before += result["before_nodes"]
                total_nodes_after += result["after_nodes"]
                total_classes_before += result["before_classes"]
                total_classes_after += result["after_classes"]
                if result["cache_hit"]:
                    avoided += len(images)
                else:
                    actual_fitness_evals += len(images)
                gen_best = max(gen_best, result["score"])
                gen_candidates.append(result)

            elapsed = time.perf_counter() - gen_start
            best = max(best, gen_best)
            records.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "generation": generation + 1,
                    "candidates": candidate_count,
                    "best_fitness": best,
                    "generation_best": gen_best,
                    "generation_seconds": elapsed,
                    "fitness_evaluations": actual_fitness_evals,
                    "cumulative_seconds": sum(
                        r["generation_seconds"]
                        for r in records
                        if r["mode"] == mode and r["seed"] == seed
                    )
                    + elapsed,
                    "cache_hits": sum(r["cache_hit"] for r in gen_candidates),
                    "duplicate_rate": 1.0
                    - len({r["key"] for r in gen_candidates}) / population,
                }
            )
        seed_summaries[seed] = {
            "best": best,
            "candidate_count": candidate_count,
            "fitness_evaluations": actual_fitness_evals,
            "fitness_evaluations_avoided": avoided,
            "saturation_seconds": sat_total,
            "verification_seconds": verification_seconds,
            "wall_seconds": sum(
                r["generation_seconds"]
                for r in records
                if r["mode"] == mode and r["seed"] == seed
            ),
            "mean_nodes_before": total_nodes_before / max(candidate_count, 1),
            "mean_nodes_after": total_nodes_after / max(candidate_count, 1),
            "mean_classes_before": total_classes_before / max(candidate_count, 1),
            "mean_classes_after": total_classes_after / max(candidate_count, 1),
        }
    return records, seed_summaries, total_rule_hits


def run_wallclock(mode, seeds, seconds, max_candidates, nodes, images):
    rows = []
    seed_summary = {}
    for seed in seeds:
        rng = np.random.default_rng(seed ^ 0xA117)
        params = rng.integers(0, 255, 128).tolist()
        cache = {}
        hit_counts = {}
        start = time.perf_counter()
        best = 0.0
        index = 0
        while time.perf_counter() - start < seconds and index < max_candidates:
            graph_seed = seed * 1_000_003 + index
            graph, root = sample_graph(graph_seed, nodes)
            result = evaluate_candidate(
                mode, graph, root, params, images, cache, hit_counts
            )
            best = max(best, result["score"])
            index += 1
            rows.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "candidate": index,
                    "seconds": time.perf_counter() - start,
                    "best_fitness": best,
                }
            )
        seed_summary[seed] = {
            "best": best,
            "candidates": index,
            "seconds": time.perf_counter() - start,
        }
    return rows, seed_summary


def write_results(out_dir, fixed_records, summary_rows, wall_rows, tests):
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = out_dir / "benchmark_generations.csv"
    with fixed_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fixed_records[0]))
        writer.writeheader()
        writer.writerows(fixed_records)

    summary_path = out_dir / "benchmark_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    wall_path = out_dir / "benchmark_wallclock.csv"
    with wall_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(wall_rows[0]))
        writer.writeheader()
        writer.writerows(wall_rows)

    md = [
        "# Rule benchmark",
        "",
        "Fixed-generation comparison of reproducible CGP-grammar genomes. "
        "A fixed parameter vector per seed is shared across candidates so cache "
        "reuse only occurs for identical evaluated parameter contexts.",
        "",
        "## Summary (equal candidate budget)",
        "",
        "| Mode | Final best mean ± std | Median | Fitness evals | Avoided | Saturation sec | Verification sec | Mean e-nodes before → after |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md.append(
            f"| {row['mode']} | {row['best_mean']:.4f} ± {row['best_std']:.4f} | "
            f"{row['best_median']:.4f} | {row['fitness_evaluations']} | "
            f"{row['fitness_evaluations_avoided']} | {row['saturation_seconds_mean']:.3f} | "
            f"{row['verification_seconds_mean']:.3f} | "
            f"{row['mean_nodes_before']:.1f} → {row['mean_nodes_after']:.1f} |"
        )
    md.extend(
        [
            "",
            "## Paired quality test",
            "",
            tests,
            "",
            "## Equal wall-clock budget",
            "",
            "| Mode | Mean candidates per seed | Mean best IoU |",
            "|---|---:|---:|",
        ]
    )
    for row in summary_rows:
        md.append(
            f"| {row['mode']} | {row['wallclock_candidates_mean']:.1f} | "
            f"{row['wallclock_best_mean']:.4f} |"
        )
    md.extend(
        [
            "",
            "The same per-seed wall-time budget was used for every mode; raw "
            "curves and per-seed observations are in `benchmark_wallclock.csv`.",
            "",
            "## Wall-clock comparison",
            "",
            "See `fitness_vs_time.png` for the convergence plot.",
            "",
            "## Limitations",
            "",
            "- This compares fixed random CGP-grammar candidate batches, not the "
            "project's mutation/acceptance loop. The live `ceggp.py` path now "
            "supports saturation; this harness isolates candidate/cache effects.",
            "- `APPROX_RULES` is empty; `exact+approx` therefore currently matches `exact`.",
            "- Dataset and seeds are recorded in the CSV outputs. This run does "
            "not establish that saturation improves segmentation quality.",
        ]
    )
    (out_dir / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    modes = sorted({row["mode"] for row in fixed_records})
    generations = sorted({row["generation"] for row in fixed_records})
    plt.figure(figsize=(8, 5))
    for mode in modes:
        means, lows, highs = [], [], []
        for gen in generations:
            values = np.array(
                [
                    r["best_fitness"]
                    for r in fixed_records
                    if r["mode"] == mode and r["generation"] == gen
                ]
            )
            means.append(float(values.mean()))
            lows.append(float(np.quantile(values, 0.025)))
            highs.append(float(np.quantile(values, 0.975)))
        plt.plot(generations, means, marker="o", label=mode)
        plt.fill_between(generations, lows, highs, alpha=0.15)
    plt.xlabel("Generation (fixed candidate count)")
    plt.ylabel("Best training IoU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fitness_vs_generation.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    for mode in modes:
        x_values = sorted(
            {
                r["fitness_evaluations"]
                for r in fixed_records
                if r["mode"] == mode
            }
        )
        means, lows, highs = [], [], []
        for x_value in x_values:
            values = np.array(
                [
                    r["best_fitness"]
                    for r in fixed_records
                    if r["mode"] == mode
                    and r["fitness_evaluations"] == x_value
                ]
            )
            means.append(float(values.mean()))
            lows.append(float(np.quantile(values, 0.025)))
            highs.append(float(np.quantile(values, 0.975)))
        plt.plot(x_values, means, marker="o", label=mode)
        plt.fill_between(x_values, lows, highs, alpha=0.15)
    plt.xlabel("Actual fitness evaluations")
    plt.ylabel("Best training IoU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fitness_vs_evaluations.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    for mode in modes:
        for seed in sorted({r["seed"] for r in wall_rows}):
            seq = [
                r
                for r in wall_rows
                if r["mode"] == mode and r["seed"] == seed
            ]
            if seq:
                plt.step(
                    [r["seconds"] for r in seq],
                    [r["best_fitness"] for r in seq],
                    where="post",
                    alpha=0.15,
                )
        max_time = max(
            r["seconds"] for r in wall_rows if r["mode"] == mode
        )
        grid = np.linspace(0, max_time, 50)
        seed_curves = []
        for seed in sorted({r["seed"] for r in wall_rows}):
            seq = sorted(
                (
                    r
                    for r in wall_rows
                    if r["mode"] == mode and r["seed"] == seed
                ),
                key=lambda r: r["seconds"],
            )
            if seq:
                times = np.array([r["seconds"] for r in seq])
                vals = np.array([r["best_fitness"] for r in seq])
                aligned = []
                for t in grid:
                    ix = np.searchsorted(times, t, side="right") - 1
                    aligned.append(0.0 if ix < 0 else vals[ix])
                seed_curves.append(np.asarray(aligned))
        if seed_curves:
            arr = np.vstack(seed_curves)
            plt.plot(grid, arr.mean(axis=0), label=mode)
            plt.fill_between(
                grid,
                np.quantile(arr, 0.025, axis=0),
                np.quantile(arr, 0.975, axis=0),
                alpha=0.15,
            )
    plt.xlabel("Wall-clock seconds per seed")
    plt.ylabel("Best training IoU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fitness_vs_time.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dent")
    parser.add_argument("--images", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=15)
    parser.add_argument("--wall-seconds", type=float, default=1.0)
    parser.add_argument("--max-wall-candidates", type=int, default=100)
    parser.add_argument(
        "--modes", nargs="+", default=["none", "exact", "exact+approx"]
    )
    parser.add_argument("--out", type=Path, default=Path("reports/rule_benchmark"))
    args = parser.parse_args()

    images = load_benchmark_images(args.dataset, args.images)
    seeds = list(range(args.seeds))
    fixed_records = []
    summary_rows = []
    wall_rows = []
    fixed_by_mode = {}
    wall_by_mode = {}

    for mode in args.modes:
        if mode not in {"none", "exact", "exact+approx"}:
            raise ValueError(f"unknown rule mode: {mode}")
        records, summaries, rule_hits = run_fixed(
            mode,
            seeds,
            args.generations,
            args.population,
            args.nodes,
            images,
        )
        fixed_records.extend(records)
        fixed_by_mode[mode] = summaries
        values = np.array([summaries[seed]["best"] for seed in seeds])
        summary_rows.append(
            {
                "mode": mode,
                "dataset": args.dataset,
                "seeds": args.seeds,
                "generations": args.generations,
                "population": args.population,
                "best_mean": float(values.mean()),
                "best_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "best_median": float(np.median(values)),
                "fitness_evaluations": sum(
                    summaries[s]["fitness_evaluations"] for s in seeds
                ),
                "fitness_evaluations_avoided": sum(
                    summaries[s]["fitness_evaluations_avoided"] for s in seeds
                ),
                "saturation_seconds_mean": float(
                    np.mean([summaries[s]["saturation_seconds"] for s in seeds])
                ),
                "verification_seconds_mean": float(
                    np.mean([summaries[s]["verification_seconds"] for s in seeds])
                ),
                "mean_nodes_before": float(
                    np.mean([summaries[s]["mean_nodes_before"] for s in seeds])
                ),
                "mean_nodes_after": float(
                    np.mean([summaries[s]["mean_nodes_after"] for s in seeds])
                ),
                "mean_classes_before": float(
                    np.mean([summaries[s]["mean_classes_before"] for s in seeds])
                ),
                "mean_classes_after": float(
                    np.mean([summaries[s]["mean_classes_after"] for s in seeds])
                ),
                "rule_hits": str(rule_hits),
            }
        )

        per_seed_wall, wall_summary = run_wallclock(
            mode,
            seeds,
            args.wall_seconds,
            args.max_wall_candidates,
            args.nodes,
            images,
        )
        wall_by_mode[mode] = wall_summary
        wall_rows.extend(per_seed_wall)
        summary_rows[-1]["wallclock_candidates_mean"] = float(
            np.mean([wall_summary[s]["candidates"] for s in seeds])
        )
        summary_rows[-1]["wallclock_best_mean"] = float(
            np.mean([wall_summary[s]["best"] for s in seeds])
        )

    tests = []
    if "none" in fixed_by_mode:
        baseline = np.array([fixed_by_mode["none"][s]["best"] for s in seeds])
        for mode in args.modes:
            if mode == "none":
                continue
            candidate = np.array([fixed_by_mode[mode][s]["best"] for s in seeds])
            try:
                if np.array_equal(baseline, candidate):
                    tests.append(
                        f"- none vs {mode}: all paired scores tied (p=1, effect=0)"
                    )
                    continue
                stat = wilcoxon(baseline, candidate, zero_method="wilcox")
                diff = candidate - baseline
                nonzero = diff[diff != 0]
                ranks = rankdata(np.abs(nonzero))
                positive = ranks[nonzero > 0].sum()
                negative = ranks[nonzero < 0].sum()
                effect = (positive - negative) / max(positive + negative, 1)
                tests.append(
                    f"- none vs {mode}: Wilcoxon p={stat.pvalue:.6g}, "
                    f"paired rank-biserial effect={effect:.3f}"
                )
            except ValueError as exc:
                tests.append(f"- none vs {mode}: test unavailable ({exc})")

    if "none" in wall_by_mode:
        baseline = np.array([wall_by_mode["none"][seed]["best"] for seed in seeds])
        for mode in args.modes:
            if mode == "none":
                continue
            candidate = np.array([wall_by_mode[mode][seed]["best"] for seed in seeds])
            if np.array_equal(baseline, candidate):
                tests.append(
                    f"- equal wall time, none vs {mode}: all paired scores tied "
                    "(p=1, effect=0)"
                )
                continue
            try:
                stat = wilcoxon(baseline, candidate, zero_method="wilcox")
                diff = candidate - baseline
                nonzero = diff[diff != 0]
                ranks = rankdata(np.abs(nonzero))
                positive = ranks[nonzero > 0].sum()
                negative = ranks[nonzero < 0].sum()
                effect = (positive - negative) / max(positive + negative, 1)
                tests.append(
                    f"- equal wall time, none vs {mode}: Wilcoxon "
                    f"p={stat.pvalue:.6g}, paired rank-biserial effect={effect:.3f}"
                )
            except ValueError as exc:
                tests.append(
                    f"- equal wall time, none vs {mode}: test unavailable ({exc})"
                )

    write_results(
        args.out,
        fixed_records,
        summary_rows,
        wall_rows,
        "\n".join(tests) if tests else "No paired test was computed.",
    )
    print(f"wrote benchmark files to {args.out}")


if __name__ == "__main__":
    main()
