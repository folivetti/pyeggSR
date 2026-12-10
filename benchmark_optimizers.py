"""
Phase 2/3 - optimizer benchmark harness (prompt_opt.md).

Benchmarks three constant tuners on the top-N expressions selected in the
sensitivity phase, using the parameters and search ranges recorded in
sensitivity_mask.json:

    cmaes : CMA-ES (cmaes library)          - incumbent baseline
    de    : Differential Evolution (scipy)  - challenger 1
    tpe   : Bayesian optimization (Optuna TPE) - challenger 2

For every expression x optimizer x seed it runs the tuner on the constants
with mask_high == true, inside their recommended `range` bounds, minimizing
the loss "1 - mean IoU" (train split) with an identical evaluation budget.
All randomness derives from MASTER_SEED. One loss evaluation = one call to
sensitivity._loss_on (find_equivalences.eval_tree + evaluate.compute_iou,
proven identical to evaluate_egraph in the sensitivity phase), on integer
constants (rounded, clipped to bounds). Failed evaluations (NaN/inf/errors)
get the single penalty PENALTY = 10.0 for every optimizer.

Outputs (reports/optimizer_benchmark/):
    runs.json                            - per-run logs (incl. best-so-far curves)
    convergence_per_expression.png       - median best-so-far + IQR per expression
    convergence_aggregate.png            - aggregate curves
    report.md                            - Phase 3 report tables

Usage:
    /usr/local/anaconda3/bin/python3 benchmark_optimizers.py
"""

import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import sensitivity as sens

# ---------------------------------------------------------------------------
# Configuration (stated in the report)
# ---------------------------------------------------------------------------
MASK_PATH = "sensitivity_mask.json"
OUT_DIR = "reports/optimizer_benchmark"
MASTER_SEED = 42
N_EXPR = 10
K_SEEDS = 10
BUDGET = 300          # loss evaluations per run (identical for all optimizers)
PENALTY = 10.0        # failed evaluation -> 10 x max possible loss (1-IoU <= 1)
TIE_TOL = 1e-6        # win/tie/loss tolerance on median final loss
OPTIMIZERS = ["cmaes", "de", "tpe"]
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)


class BudgetExceeded(Exception):
    """Control flow: the evaluation budget is exhausted (expected, documented)."""


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
_W = {}


def _init_worker():
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    if "train" not in _W:
        _W["train"], _W["test"] = sens._load_split(sens.DATASET)


def make_objective(expr, base_full, dims, lo, hi):
    """Minimize 1 - mean IoU (train) over the tuned integer constants."""
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    st = {"n": 0, "failed": 0, "violations": 0, "best": np.inf, "best_x": None}
    curve = []

    def obj(x):
        if st["n"] >= BUDGET:
            raise BudgetExceeded()
        st["n"] += 1
        x = np.asarray(x, dtype=float)
        if np.any(x < lo) or np.any(x > hi):
            st["violations"] += 1
            x = np.clip(x, lo, hi)
        params = list(base_full)
        xt = []
        for d, j in enumerate(dims):
            v = int(np.clip(np.floor(x[d] + 0.5), lo[d], hi[d]))
            params[j] = v
            xt.append(v)
        loss = sens._loss_on(expr, params, _W["train"])
        if not np.isfinite(loss):
            st["failed"] += 1
            loss = PENALTY
        if loss < st["best"]:
            st["best"] = loss
            st["best_x"] = xt
        curve.append([st["n"], st["best"]])
        return loss

    return obj, st, curve


# ---------------------------------------------------------------------------
# Optimizers (identical objective, initial point and budget)
# ---------------------------------------------------------------------------
def run_cmaes(obj, x0, lo, hi, seed):
    """CMA-ES in a normalized unit box (sigma0 = 0.2), mean = x0."""
    from cmaes import CMA

    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    span = hi - lo
    y0 = (np.asarray(x0, float) - lo) / span
    opt = CMA(mean=y0, sigma=0.2, bounds=np.array([[0.0, 1.0]] * len(y0)),
              seed=seed)
    while not opt.should_stop():
        solutions = []
        for _ in range(opt.population_size):
            y = opt.ask()
            f = obj(lo + y * span)
            solutions.append((y, f))
        opt.tell(solutions)


def run_de(obj, x0, lo, hi, seed):
    """Differential Evolution with x0 in the initial population.

    tol=0/atol=-inf disable the convergence test so plateau collapse cannot
    stop the search early; the budget stops it (BudgetExceeded).
    """
    from scipy.optimize import differential_evolution

    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    dim = len(x0)
    pop = max(5, 4 * dim)
    rng = np.random.default_rng(seed)
    init = np.vstack([np.asarray(x0, float),
                      rng.uniform(lo, hi, (pop - 1, dim))])
    differential_evolution(
        obj, bounds=list(zip(lo, hi)), init=init, seed=seed,
        polish=False, tol=0.0, atol=-np.inf, maxiter=10**6,
    )


def run_tpe(obj, x0, lo, hi, seed):
    """Optuna TPE over integer constants, x0 enqueued as the first trial."""
    import optuna
    from optuna.samplers import TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dim = len(x0)
    study = optuna.create_study(sampler=TPESampler(seed=seed),
                                direction="minimize")
    study.enqueue_trial({f"x{d}": float(x0[d]) for d in range(dim)})

    def wrapped(trial):
        x = np.array([
            trial.suggest_int(f"x{d}", int(lo[d]), int(hi[d]))
            for d in range(dim)
        ], dtype=float)
        return obj(x)

    study.optimize(wrapped, n_trials=BUDGET, catch=())


# ---------------------------------------------------------------------------
# One run = one (expression, optimizer, seed) task
# ---------------------------------------------------------------------------
def run_one(task):
    _init_worker()
    expr_id = task["expr_id"]
    opt_name = task["optimizer"]
    expr = sens.parse_expr(task["expr_str"])
    dims = task["dims"]
    lo, hi = task["lo"], task["hi"]
    obj, st, curve = make_objective(
        expr, task["base_full"], dims, lo, hi
    )
    t0 = time.perf_counter()
    try:
        {"cmaes": run_cmaes, "de": run_de, "tpe": run_tpe}[opt_name](
            obj, task["x0"], lo, hi, task["run_seed"]
        )
    except BudgetExceeded:
        pass  # documented budget stop
    wall = time.perf_counter() - t0

    best_x = st["best_x"] if st["best_x"] is not None else list(task["x0"])
    best_params = list(task["base_full"])
    for d, j in enumerate(dims):
        best_params[j] = int(best_x[d])
    test_loss = sens._loss_on(expr, best_params, _W["test"])

    return {
        "expr_id": expr_id,
        "optimizer": opt_name,
        "seed_index": task["k"],
        "run_seed": task["run_seed"],
        "dims": dims,
        "x0": list(map(int, task["x0"])),
        "final_loss": float(st["best"]),
        "best_x": list(map(int, best_x)),
        "test_loss_at_best": float(test_loss),
        "wall_time_s": float(wall),
        "n_evals": int(st["n"]),
        "n_failed": int(st["failed"]),
        "bound_violations": int(st["violations"]),
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
def build_tasks():
    with open(MASK_PATH) as fh:
        mask = json.load(fh)
    tasks = []
    for expr_idx, (expr_id, e) in enumerate(
        sorted(mask["expressions"].items())[:N_EXPR]
    ):
        dims, lo, hi = [], [], []
        for j, high in enumerate(e["mask_high"]):
            if high and e["range"] is not None and e["range"][j] is not None:
                rlo, rhi = e["range"][j]
                if int(rhi) > int(rlo):
                    dims.append(j)
                    lo.append(int(rlo))
                    hi.append(int(rhi))
        if not dims:
            raise ValueError(f"{expr_id}: no tunable constants")
        for k in range(K_SEEDS):
            x0_rng = np.random.default_rng(
                np.random.SeedSequence([MASTER_SEED, expr_idx, k, 0])
            )
            x0 = [int(x0_rng.integers(lo[d], hi[d] + 1)) for d in range(len(dims))]
            run_seed = int(np.random.SeedSequence(
                [MASTER_SEED, expr_idx, k, 1]).generate_state(1)[0])
            for opt_name in OPTIMIZERS:
                tasks.append({
                    "expr_id": expr_id,
                    "expr_str": e["expr_str"],
                    "base_full": e["baseline"],
                    "dims": dims, "lo": lo, "hi": hi,
                    "k": k, "x0": x0, "run_seed": run_seed,
                    "optimizer": opt_name,
                })
    return tasks


# ---------------------------------------------------------------------------
# Statistics / report
# ---------------------------------------------------------------------------
def pad_curve(curve, budget=BUDGET):
    ys = np.empty(budget)
    best = np.nan
    got = dict(curve)
    for i in range(1, budget + 1):
        if i in got:
            best = got[i]
        ys[i - 1] = best
    return ys


def summarize(runs):
    """Per (expr, optimizer) stats and aggregate tests."""
    from scipy.stats import kendalltau, spearmanr, wilcoxon, friedmanchisquare

    by_key = {}
    for r in runs:
        by_key.setdefault((r["expr_id"], r["optimizer"]), []).append(r)

    expr_ids = sorted({r["expr_id"] for r in runs})
    table = {}
    best_known = {}
    for eid in expr_ids:
        best_known[eid] = min(
            r["final_loss"] for r in runs if r["expr_id"] == eid
        )
    for key, rs in by_key.items():
        losses = np.array([r["final_loss"] for r in rs])
        times = np.array([r["wall_time_s"] for r in rs])
        succ = np.mean(losses <= 1.05 * best_known[key[0]] + 1e-12)
        table[key] = {
            "median": float(np.median(losses)),
            "iqr": float(np.percentile(losses, 75) - np.percentile(losses, 25)),
            "best": float(losses.min()),
            "median_time_s": float(np.median(times)),
            "success_rate": float(succ),
            "median_evals": float(np.median([r["n_evals"] for r in rs])),
        }

    # per-expression ranks by median final loss (average ranks on ties)
    from scipy.stats import rankdata
    mean_rank = {o: [] for o in OPTIMIZERS}
    for eid in expr_ids:
        meds = np.array([table[(eid, o)]["median"] for o in OPTIMIZERS])
        ranks = rankdata(meds, method="average")
        for i, o in enumerate(OPTIMIZERS):
            mean_rank[o].append(float(ranks[i]))
    mean_rank = {o: float(np.mean(v)) for o, v in mean_rank.items()}

    # Friedman test on the per-expression rank matrix
    rank_matrix = [
        [table[(eid, o)]["median"] for o in OPTIMIZERS] for eid in expr_ids
    ]
    try:
        fried_stat, fried_p = friedmanchisquare(*zip(*rank_matrix))
    except ValueError:
        fried_stat, fried_p = float("nan"), float("nan")

    # win/tie/loss and paired Wilcoxon (per-expression medians) vs cmaes
    comparisons = {}
    base_med = np.array([table[(eid, "cmaes")]["median"] for eid in expr_ids])
    raw_p = {}
    for o in OPTIMIZERS:
        if o == "cmaes":
            continue
        med = np.array([table[(eid, o)]["median"] for eid in expr_ids])
        w = int(np.sum(med < base_med - TIE_TOL))
        t = int(np.sum(np.abs(med - base_med) <= TIE_TOL))
        l = int(np.sum(med > base_med + TIE_TOL))
        try:
            stat, p = wilcoxon(med, base_med, alternative="two-sided")
            stat, p = float(stat), float(p)
        except ValueError:  # all differences zero
            stat, p = 0.0, 1.0
        comparisons[o] = {"win": w, "tie": t, "loss": l,
                          "wilcoxon_stat": stat, "wilcoxon_p_raw": p}
        raw_p[o] = p
    # Holm-Bonferroni correction over the 2 challenger comparisons
    ordered = sorted(raw_p, key=raw_p.get)
    running = 0.0
    for i, o in enumerate(ordered):
        # Holm adjusted p-values must be monotone in rank: take the
        # cumulative max over the step-down multipliers
        running = max(running, min(1.0, raw_p[o] * (len(ordered) - i)))
        comparisons[o]["wilcoxon_p_holm"] = float(running)

    # ranking stability: order of expressions under each tuner
    rank_orders = {}
    for o in OPTIMIZERS:
        meds = np.array([table[(eid, o)]["median"] for eid in expr_ids])
        rank_orders[o] = meds
    stability = {}
    for i, o1 in enumerate(OPTIMIZERS):
        for o2 in OPTIMIZERS[i + 1:]:
            sp = spearmanr(rank_orders[o1], rank_orders[o2])
            kt = kendalltau(rank_orders[o1], rank_orders[o2])
            stability[f"{o1} vs {o2}"] = {
                "spearman_r": float(sp.statistic), "spearman_p": float(sp.pvalue),
                "kendall_tau": float(kt.statistic), "kendall_p": float(kt.pvalue),
            }

    return {
        "table": table, "best_known": best_known, "mean_rank": mean_rank,
        "friedman": {"stat": float(fried_stat), "p": float(fried_p)},
        "vs_cmaes": comparisons, "rank_stability": stability,
        "expr_ids": expr_ids,
    }


def make_plots(runs, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {}
    for r in runs:
        by_key.setdefault((r["expr_id"], r["optimizer"]), []).append(r)

    def curve_stats(key):
        M = np.array([pad_curve(r["curve"]) for r in by_key[key]])
        return (np.median(M, axis=0),
                np.percentile(M, 25, axis=0),
                np.percentile(M, 75, axis=0))

    colors = {"cmaes": "tab:blue", "de": "tab:orange", "tpe": "tab:green"}
    xs = np.arange(1, BUDGET + 1)

    fig, axes = plt.subplots(2, 5, figsize=(22, 8), sharex=True)
    for ax, eid in zip(axes.ravel(), stats["expr_ids"]):
        for o in OPTIMIZERS:
            med, q1, q3 = curve_stats((eid, o))
            ax.plot(xs, med, color=colors[o], label=o)
            ax.fill_between(xs, q1, q3, color=colors[o], alpha=0.2)
        ax.set_title(eid)
        ax.set_xlabel("evaluations")
        ax.set_ylabel("best-so-far loss")
    axes.ravel()[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "convergence_per_expression.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for o in OPTIMIZERS:
        M = np.array([
            pad_curve(r["curve"]) for r in runs if r["optimizer"] == o
        ])
        med = np.median(M, axis=0)
        ax.plot(xs, med, color=colors[o], label=o)
        ax.fill_between(xs, np.percentile(M, 25, axis=0),
                        np.percentile(M, 75, axis=0),
                        color=colors[o], alpha=0.2)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("best-so-far loss (all expressions and seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "convergence_aggregate.png"), dpi=110)
    plt.close(fig)


def write_report(runs, stats, fd_lines):
    lines = [
        "# Optimizer benchmark - Phase 3 report",
        "",
        f"- expressions: {len(stats['expr_ids'])} (from {MASK_PATH}), "
        f"seeds K = {K_SEEDS}, budget = {BUDGET} loss evaluations/run, "
        f"master seed = {MASTER_SEED}",
        "- tuners: cmaes (baseline), de (challenger), tpe (challenger); "
        "all tune only `mask_high` constants within their `range` bounds, "
        "starting from the same x0 per (expression, seed)",
        "- objective: 1 - mean IoU (train split), integer constants "
        "(rounded/clipped); failed evaluations get PENALTY = "
        f"{PENALTY} for every optimizer",
        f"- success rate = fraction of runs with final loss <= 1.05 x "
        f"best-known loss of that expression",
        "",
        "## Differentiability check (finite differences)",
        "",
    ]
    lines += ["```"] + fd_lines + ["```", ""]
    lines += [
        "## Per-expression results",
        "",
        "| expression | optimizer | median | IQR | best | median time (s) "
        "| success | median evals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for eid in stats["expr_ids"]:
        for o in OPTIMIZERS:
            t = stats["table"][(eid, o)]
            lines.append(
                f"| {eid} | {o} | {t['median']:.4f} | {t['iqr']:.4f} "
                f"| {t['best']:.4f} | {t['median_time_s']:.1f} "
                f"| {t['success_rate']:.2f} | {t['median_evals']:.0f} |"
            )
    lines += [
        "",
        "## Aggregate",
        "",
        f"- Friedman test on per-expression median losses: "
        f"stat = {stats['friedman']['stat']:.3f}, "
        f"p = {stats['friedman']['p']:.4g}",
        "",
        "| optimizer | mean rank | win/tie/loss vs cmaes | Wilcoxon p (raw) "
        "| Wilcoxon p (Holm) |",
        "|---|---|---|---|---|",
    ]
    for o in OPTIMIZERS:
        if o == "cmaes":
            lines.append(f"| {o} | {stats['mean_rank'][o]:.2f} | - | - | - |")
        else:
            c = stats["vs_cmaes"][o]
            lines.append(
                f"| {o} | {stats['mean_rank'][o]:.2f} "
                f"| {c['win']}/{c['tie']}/{c['loss']} "
                f"| {c['wilcoxon_p_raw']:.4g} | {c['wilcoxon_p_holm']:.4g} |"
            )
    lines += [
        "",
        "Wilcoxon signed-rank is computed on per-expression median final "
        "losses (n = 10 paired expressions); Holm-Bonferroni corrects the two "
        "challenger-vs-baseline comparisons.",
        "",
        "## Ranking stability (order of the top-N expressions)",
        "",
        "| pair | Spearman r | p | Kendall tau | p |",
        "|---|---|---|---|---|",
    ]
    for pair, s in stats["rank_stability"].items():
        lines.append(
            f"| {pair} | {s['spearman_r']:.3f} | {s['spearman_p']:.4g} "
            f"| {s['kendall_tau']:.3f} | {s['kendall_p']:.4g} |"
        )
    lines += [
        "",
        "## Convergence plots",
        "",
        "- `convergence_per_expression.png` - median best-so-far with IQR band, "
        "per expression",
        "- `convergence_aggregate.png` - median best-so-far with IQR band over "
        "all expressions and seeds",
        "",
    ]
    with open(os.path.join(OUT_DIR, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Differentiability check (Phase 1 evidence, reproduced for the record)
# ---------------------------------------------------------------------------
def fd_check():
    with open(MASK_PATH) as fh:
        mask = json.load(fh)
    _init_worker()
    rng = np.random.default_rng(0)
    lines = []
    for eid in ["dent_Dent_01", "dent_Dent_03", "dent_Dent_06", "dent_Dent_10"]:
        e = mask["expressions"][eid]
        expr = sens.parse_expr(e["expr_str"])
        dims = [j for j, m in enumerate(e["mask_high"])
                if m and e["range"] is not None and e["range"][j] is not None]
        lo = np.array([e["range"][j][0] for j in dims], float)
        hi = np.array([e["range"][j][1] for j in dims], float)
        base = e["baseline"]
        obj, st, _ = make_objective(expr, base, dims, lo, hi)
        pts = [np.array([base[j] for j in dims], float)]
        for _ in range(3):
            pts.append(rng.uniform(lo, hi))
        stats = {h: [0, 0] for h in (0.25, 1.0, 10.0)}
        st["n"] = 0  # do not charge the fd probe to any budget
        for x in pts:
            for h in (0.25, 1.0, 10.0):
                for d in range(len(dims)):
                    xp, xm = x.copy(), x.copy()
                    xp[d] = min(hi[d], x[d] + h)
                    xm[d] = max(lo[d], x[d] - h)
                    if xp[d] == xm[d]:
                        continue
                    st["n"] = 0
                    g = (obj(xp) - obj(xm)) / (xp[d] - xm[d])
                    stats[h][1] += 1
                    if g == 0.0:
                        stats[h][0] += 1
        lines.append(
            f"{eid} (n={len(dims)}): "
            + "; ".join(f"h={h}: {z}/{t} zero grad"
                        for h, (z, t) in stats.items())
        )
    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    print(f"[benchmark] masters seed={MASTER_SEED} K={K_SEEDS} "
          f"budget={BUDGET} workers={N_WORKERS}")

    fd_lines = fd_check()
    print("[benchmark] differentiability check:")
    for ln in fd_lines:
        print("   ", ln)

    tasks = build_tasks()
    print(f"[benchmark] {len(tasks)} runs "
          f"({N_EXPR} expr x {len(OPTIMIZERS)} optimizers x {K_SEEDS} seeds)")

    runs = []
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
    ) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            runs.append(r)
            if (i + 1) % 30 == 0:
                print(f"[benchmark] {i + 1}/{len(tasks)} runs "
                      f"[{time.time() - t0:.0f}s]", flush=True)

    with open(os.path.join(OUT_DIR, "runs.json"), "w") as fh:
        json.dump(runs, fh)

    stats = summarize(runs)
    make_plots(runs, stats)
    write_report(runs, stats, fd_lines)

    print("[benchmark] mean ranks:", stats["mean_rank"])
    for o, c in stats["vs_cmaes"].items():
        print(f"[benchmark] {o} vs cmaes: W/T/L={c['win']}/{c['tie']}/{c['loss']} "
              f"wilcoxon p={c['wilcoxon_p_raw']:.4g} "
              f"holm p={c['wilcoxon_p_holm']:.4g}")
    print(f"[benchmark] wrote {OUT_DIR}/ "
          f"[total {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
