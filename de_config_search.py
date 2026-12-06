"""
de_config_search.py - find the best Differential Evolution configuration for
post-CGP constant tuning on the dent_Dent benchmark suite.

Two-stage search over scipy.optimize.differential_evolution settings, holding
the benchmark protocol fixed (same expressions, sensitivity_mask ranges,
identical initial points, master seed 42, budget = 300 loss evaluations,
loss = 1 - mean IoU on the train split, polish=False, tol=0, atol=-inf):

  stage 1: screen every config on seeds 0..2 (the same (expression, seed)
           pairs as benchmark_optimizers.py, so results are paired)
  stage 2: the two best configs get the remaining seeds 3..9

The benchmark's recorded default-DE runs (reports/optimizer_benchmark/runs.json)
are reused as the "default" config: same code path, x0 and seeds.

Usage:
    /usr/local/anaconda3/bin/python3 de_config_search.py
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import benchmark_optimizers as B

OUT_DIR = "reports/de_config_search"
RUNS_PATH = os.path.join(OUT_DIR, "de_config_runs.json")
BENCH_RUNS = "reports/optimizer_benchmark/runs.json"
SCREEN_SEEDS = (0, 1, 2)
CONFIRM_SEEDS = tuple(range(3, 10))

# Note: scipy's default mutation is the dither (0.5, 1.0) - that is the
# benchmark's "default" DE. Each config changes one aspect of it.
CONFIGS = {
    "default":       {},                                    # best1bin, dither (0.5,1), CR 0.7
    "F05":           {"mutation": 0.5},                     # fixed F, no dither
    "F08":           {"mutation": 0.8},
    "F03":           {"mutation": 0.3},
    "dither05-09":   {"mutation": (0.5, 0.9)},
    "CR03":          {"recombination": 0.3},
    "CR09":          {"recombination": 0.9},
    "rand1bin":      {"strategy": "rand1bin"},
    "cur2best1bin":  {"strategy": "currenttobest1bin"},
    "rand2best1bin": {"strategy": "randtobest1bin"},
    "pop15":         {"pop_rows": 15},
    "pop30":         {"pop_rows": 30},
}


# Best configuration found by the search (stage 1 + stage 2, see report):
# scipy DE 'currenttobest1bin' with everything else at the benchmark default
# (mutation dither (0.5, 1.0), recombination 0.7, pop = max(5, 4*dim) rows).
BEST_DE_CFG = {"strategy": "currenttobest1bin"}


def run_de_cfg(obj, x0, lo, hi, seed, cfg):
    from scipy.optimize import differential_evolution

    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    dim = len(x0)
    pop = cfg.get("pop_rows", max(5, 4 * dim))
    rng = np.random.default_rng(seed)
    init = np.vstack([np.asarray(x0, float),
                      rng.uniform(lo, hi, (pop - 1, dim))])
    kwargs = dict(bounds=list(zip(lo, hi)), init=init, seed=seed,
                  polish=False, tol=0.0, atol=-np.inf, maxiter=10 ** 6)
    for key in ("strategy", "mutation", "recombination"):
        if key in cfg:
            kwargs[key] = cfg[key]
    try:
        differential_evolution(obj, **kwargs)
    except B.BudgetExceeded:
        pass  # documented budget stop


def run_one_cfg(packed):
    task, cfg_name = packed
    B._init_worker()
    expr = B.sens.parse_expr(task["expr_str"])
    dims, lo, hi = task["dims"], task["lo"], task["hi"]
    obj, st, curve = B.make_objective(expr, task["base_full"], dims, lo, hi)

    t0 = time.perf_counter()
    run_de_cfg(obj, task["x0"], lo, hi, task["run_seed"], CONFIGS[cfg_name])
    wall = time.perf_counter() - t0

    best_x = st["best_x"] if st["best_x"] is not None else list(task["x0"])
    best_params = list(task["base_full"])
    for d, j in enumerate(dims):
        best_params[j] = int(best_x[d])
    test_loss = B.sens._loss_on(expr, best_params, B._W["test"])
    final = float(st["best"])
    evals_to_best = next((n for n, b in curve if b <= final + 1e-15), st["n"])

    return {
        "expr_id": task["expr_id"], "config": cfg_name,
        "seed_index": task["k"], "run_seed": task["run_seed"],
        "dims": dims, "x0": list(map(int, task["x0"])),
        "final_loss": final, "best_x": list(map(int, best_x)),
        "test_loss_at_best": float(test_loss),
        "wall_time_s": float(wall), "n_evals": int(st["n"]),
        "n_failed": int(st["failed"]), "bound_violations": int(st["violations"]),
        "evals_to_best": int(evals_to_best),
        "curve": curve,
    }


def load_default_runs():
    """The benchmark's default-DE runs == config 'default' (same code, seeds)."""
    with open(BENCH_RUNS) as fh:
        bench = json.load(fh)
    out = []
    for r in bench:
        if r["optimizer"] != "de":
            continue
        out.append({
            "expr_id": r["expr_id"], "config": "default",
            "seed_index": r["seed_index"], "run_seed": r["run_seed"],
            "dims": r["dims"], "x0": r["x0"],
            "final_loss": r["final_loss"], "best_x": r["best_x"],
            "test_loss_at_best": r["test_loss_at_best"],
            "wall_time_s": r["wall_time_s"], "n_evals": r["n_evals"],
            "n_failed": r["n_failed"], "bound_violations": r["bound_violations"],
            "evals_to_best": next(
                (n for n, b in r["curve"] if b <= r["final_loss"] + 1e-15),
                r["n_evals"]),
            "curve": r["curve"],
        })
    return out


def score_config(runs, best_known):
    """Mean over expressions of (median final loss / best-known loss)."""
    ratios, succ = [], []
    per_expr = {}
    for eid in sorted({r["expr_id"] for r in runs}):
        losses = np.array([r["final_loss"] for r in runs if r["expr_id"] == eid])
        med = float(np.median(losses))
        per_expr[eid] = med
        ratios.append(med / best_known[eid])
        succ.extend((losses <= 1.05 * best_known[eid] + 1e-12).tolist())
    return {
        "mean_ratio": float(np.mean(ratios)),
        "success": float(np.mean(succ)),
        "per_expr": per_expr,
        "n_runs": len(runs),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    de_tasks = [t for t in B.build_tasks() if t["optimizer"] == "de"]
    by_seed = {}
    for t in de_tasks:
        by_seed.setdefault(t["k"], []).append(t)

    with open(BENCH_RUNS) as fh:
        bench = json.load(fh)
    best_known = {}
    for r in bench:
        best_known.setdefault(r["expr_id"], r["final_loss"])
        best_known[r["expr_id"]] = min(best_known[r["expr_id"]], r["final_loss"])

    runs = load_default_runs()
    print(f"[de-search] {len(CONFIGS)} configs; 'default' reused from "
          f"{BENCH_RUNS} ({len(runs)} runs)")

    # stage 1: screen all non-default configs on SCREEN_SEEDS
    stage1 = [
        (t, name) for name in CONFIGS if name != "default"
        for k in SCREEN_SEEDS for t in by_seed[k]
    ]
    print(f"[de-search] stage 1: {len(stage1)} runs", flush=True)
    with ProcessPoolExecutor(max_workers=B.N_WORKERS,
                             mp_context=get_context("spawn"),
                             initializer=B._init_worker) as ex:
        for i, r in enumerate(ex.map(run_one_cfg, stage1)):
            runs.append(r)
            if (i + 1) % 30 == 0:
                print(f"[de-search]   {i + 1}/{len(stage1)} "
                      f"[{time.time() - t0:.0f}s]", flush=True)

    def cfg_runs(name, seeds):
        return [r for r in runs if r["config"] == name
                and r["seed_index"] in seeds]

    scores = {
        name: score_config(cfg_runs(name, SCREEN_SEEDS), best_known)
        for name in CONFIGS
    }
    ranked = sorted(scores, key=lambda n: scores[n]["mean_ratio"])
    print("[de-search] stage 1 ranking (mean loss ratio to best-known):")
    for name in ranked:
        s = scores[name]
        print(f"    {name:14s} ratio={s['mean_ratio']:.4f} "
              f"success={s['success']:.2f} ({s['n_runs']} runs)")

    # stage 2: top-2 configs get the remaining seeds
    finalists = [n for n in ranked[:2] if n != "default"][:2]
    stage2 = [
        (t, name) for name in finalists
        for k in CONFIRM_SEEDS for t in by_seed[k]
    ]
    print(f"[de-search] stage 2: {stage2 and len(stage2)} runs for {finalists}",
          flush=True)
    with ProcessPoolExecutor(max_workers=B.N_WORKERS,
                             mp_context=get_context("spawn"),
                             initializer=B._init_worker) as ex:
        for i, r in enumerate(ex.map(run_one_cfg, stage2)):
            runs.append(r)
            if (i + 1) % 30 == 0:
                print(f"[de-search]   {i + 1}/{len(stage2)} "
                      f"[{time.time() - t0:.0f}s]", flush=True)

    with open(RUNS_PATH, "w") as fh:
        json.dump(runs, fh)

    # final statistics over every run collected per config
    final_scores = {}
    for name in CONFIGS:
        full = [r for r in runs if r["config"] == name]
        s = score_config(full, best_known)
        s["median_evals_to_best"] = float(np.median(
            [r["evals_to_best"] for r in full]))
        s["median_time_s"] = float(np.median([r["wall_time_s"] for r in full]))
        final_scores[name] = s
    overall = sorted(final_scores, key=lambda n: final_scores[n]["mean_ratio"])

    lines = [
        "# Best DE configuration - search report",
        "",
        "Protocol identical to the optimizer benchmark (same expressions, "
        "mask ranges, initial points, master seed 42, budget = 300 loss "
        "evaluations, loss = 1 - mean IoU train, integer constants, "
        f"penalty {B.PENALTY}); stage 1 screens on seeds "
        f"{list(SCREEN_SEEDS)}, stage 2 completes seeds {list(CONFIRM_SEEDS)} "
        "for the top-2.",
        "",
        "Scipy DE reference: strategy='best1bin', mutation=(0.5, 1.0) dither "
        "(scipy default), recombination=0.7, init = x0 + uniform rows "
        "(pop = max(5, 4*dim) rows), polish=False, tol=0, atol=-inf.",
        "",
        "| config | runs | mean loss ratio | success | median evals-to-best "
        "| median time (s) |",
        "|---|---|---|---|---|---|",
    ]
    for name in overall:
        s = final_scores[name]
        lines.append(
            f"| {name} | {s['n_runs']} | {s['mean_ratio']:.4f} "
            f"| {s['success']:.2f} | {s['median_evals_to_best']:.0f} "
            f"| {s['median_time_s']:.0f} |"
        )
    lines += [
        "",
        "mean loss ratio = mean over expressions of "
        "(median final loss / best-known loss of that expression); "
        "success = fraction of runs within 1.05 x best-known. "
        "Configurations other than 'default' and the stage-2 finalists have "
        "3 seeds; 'default' and finalists have 10.",
        "",
        "## Per-expression median final loss",
        "",
    ]
    header = "| expression | " + " | ".join(overall) + " |"
    lines.append(header)
    lines.append("|---" * (len(overall) + 1) + "|")
    for eid in sorted(best_known):
        row = [eid]
        for name in overall:
            v = final_scores[name]["per_expr"].get(eid)
            row.append(f"{v:.4f}" if v is not None else "-")
        lines.append("| " + " | ".join(row) + " |")
    with open(os.path.join(OUT_DIR, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print("[de-search] final ranking:")
    for name in overall:
        s = final_scores[name]
        print(f"    {name:14s} ratio={s['mean_ratio']:.4f} "
              f"success={s['success']:.2f} evals_to_best={s['median_evals_to_best']:.0f} "
              f"({s['n_runs']} runs)")
    print(f"[de-search] wrote {OUT_DIR}/report.md and {RUNS_PATH} "
          f"[total {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
