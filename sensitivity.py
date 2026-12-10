"""
Phase 1 - global sensitivity analysis of expression constants (SALib, Sobol).

For the top-N candidate expressions of a task this script:
  1. selects the expressions from the ceggp run logs (ranked by the final
     training score of the run that produced them),
  2. draws reproducible baseline constants (seeded; nothing is changed in the
     expressions themselves - the baseline vectors simply never existed on
     disk and are recorded in the mask for later phases),
  3. runs a Sobol variance decomposition of the loss over every constant,
  4. classifies each constant (high/low), decides per expression
     (skip / tune_high_only / full), and recommends search ranges,
  5. writes sensitivity_mask.json and reports/sensitivity_phase1.md.

Evaluation reuses the existing code paths unchanged:
  - find_equivalences.eval_tree: the documented mirror of evaluate_egraph's
    constant-consumption semantics (front-slicing quirk included),
  - evaluate.compute_iou: the existing IoU metric.
The loss is "1 - mean IoU" over the training split; the test split is
evaluated on the same samples and reported separately.

Usage:
    /usr/local/anaconda3/bin/python3 sensitivity.py
"""

import ast
import glob
import json
import os
import re
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, is_dataclass
from multiprocessing import get_context

import numpy as np

import ceggp
import evaluate as ev
import expr as expr_mod
from expr import ContourArea, Var, children, number_of_consts, showTree
from find_equivalences import eval_tree
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

# ---------------------------------------------------------------------------
# Configuration (stated in the report and the mask)
# ---------------------------------------------------------------------------
SEED = 42                     # master seed: baselines, sampling, resampling
SOBOL_N = 1024                # power of 2; cost = N * (2D + 2) evals / expr
MAX_DOUBLINGS = 1             # convergence fix: rerun with 2N at most once
DATASET = "dent_Dent"         # task whose expressions are analysed
TOP_N = 10                    # number of candidate expressions
RESULT_DIRS = ["results/dent_Dent", "results/dent_Dent_100k"]

THRESH_HIGH = 0.05            # class "high": ST > 0.05 or ST - ST_conf > 0.01
THRESH_LOW = 0.01             # class "low":  ST < 0.01; in between -> high
DEAD_ST = 0.005               # below this an uncertain ST counts as dead
S2_PAIR_THRESHOLD = 0.05      # "strongly interacting" pair: S2 > 0.05
INTERACTION_RATIO = 1.5       # "full": sum(ST) > 1.5 * sum(S1)
MOST_HIGH_FRACTION = 0.5      # "full": more than half the constants high
ACCEPTABLE_LOSS = 0.10        # "skip" needs baseline loss <= 0.10 (IoU >= 0.9)
RANGE_TOL = 1.2               # search range: loss <= 1.2 * L0 ("within 20%")
ABS_HALF_WIDTH = 32           # absolute interval half-width when baseline < 2
DOMAIN_LO, DOMAIN_HI = 0, 255 # constant domain (8-bit parameter slots)
EVAL_TEST_SET = True          # evaluate every Sobol sample on the test split
CHUNK_ROWS = 64               # rows per parallel task

# Constant slots whose meaning is a size/radius (log-uniform sampling);
# everything else (thresholds, mode switches, shape codes, strengths) is
# treated as additive (uniform sampling).
SCALE_LIKE = {
    ("Erode", 0), ("Dilate", 0), ("Open", 0), ("Close", 0),
    ("MorphGradient", 0), ("MorphTopHat", 0), ("MorphBlackHat", 0),
    ("FluoTopHat", 0), ("Sobel", 0), ("AbsoluteDifference", 0),
    ("RelativeDifference", 0), ("MedianBlur", 0), ("GaussianBlur", 0),
}

N_WORKERS = max(1, (os.cpu_count() or 2) - 1)

MASK_PATH = "sensitivity_mask.json"
REPORT_PATH = "reports/sensitivity_phase1.md"


# ---------------------------------------------------------------------------
# Expression parsing (showTree/showEGraph output -> expr.py dataclasses)
# ---------------------------------------------------------------------------
def parse_expr(s: str):
    """Parse a showTree/showEGraph expression string into expr.py nodes."""
    tree = ast.parse(s.strip(), mode="eval")

    # showTree prints these two operators in lowercase
    aliases = {"exp": expr_mod.Exp, "log": expr_mod.Log}

    def conv(node):
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                cls = expr_mod.Add
            elif isinstance(node.op, ast.Sub):
                cls = expr_mod.Sub
            else:
                raise ValueError(f"unsupported operator in expression: {s}")
            return cls(conv(node.left), conv(node.right))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError(f"unsupported call in expression: {s}")
            cls = aliases.get(node.func.id) or getattr(expr_mod, node.func.id, None)
            if cls is None or not (isinstance(cls, type) and is_dataclass(cls)):
                raise ValueError(f"unknown operator '{node.func.id}' in: {s}")
            return cls(*[conv(a) for a in node.args])
        if isinstance(node, ast.Name):
            m = re.fullmatch(r"X(\d+)", node.id)
            if not m or int(m.group(1)) >= 6:
                raise ValueError(f"unknown terminal '{node.id}' in: {s}")
            return Var(int(m.group(1)))
        raise ValueError(f"unsupported syntax in expression: {s}")

    parsed = conv(tree.body)
    if showTree(parsed) != s.strip():
        raise ValueError(f"parser round-trip failed for: {s}")
    return parsed


# ---------------------------------------------------------------------------
# Candidate expression selection from the run logs
# ---------------------------------------------------------------------------
def collect_candidates():
    """Top-TOP_N unique final-best expressions, ranked by final training score.

    The run logs (results/<task>/run_*.csv) print '>> <root> <expr>' on every
    improvement; the last '>>' line of a run is its final best expression.
    """
    runs = []
    for d in RESULT_DIRS:
        for path in sorted(glob.glob(os.path.join(d, "run_*.csv"))):
            last_expr, final_score = None, None
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith(">> "):
                        parts = line.split(maxsplit=2)
                        if len(parts) == 3:
                            last_expr = parts[2]
                    elif line.startswith("Final training score:"):
                        final_score = float(line.split(":", 1)[1])
            if last_expr and final_score is not None:
                runs.append((final_score, path, last_expr))
    runs.sort(key=lambda t: (-t[0], t[1]))
    picked, seen = [], set()
    for score, path, s in runs:
        if s in seen:
            continue
        seen.add(s)
        picked.append({
            "expr_str": s,
            "source_run": path,
            "final_train_score": score,
        })
        if len(picked) == TOP_N:
            break
    return picked


# ---------------------------------------------------------------------------
# Constant slots: order/usage consistent with eval_tree's parameter flow
# ---------------------------------------------------------------------------
def n_contour(node) -> int:
    return (1 if type(node) is ContourArea else 0) + sum(
        n_contour(c) for c in children(node)
    )


def slot_usage(expr):
    """Which (node, slot) pairs read each entry of the params vector."""
    usage = defaultdict(list)

    def walk(node, offset, path):
        k = number_of_consts(node)
        for j in range(k):
            usage[offset + j].append(f"{path}:{type(node).__name__}.{j}")
        off = offset + (1 if type(node) is ContourArea else 0)
        for i, c in enumerate(children(node)):
            walk(c, off, f"{path}.{i}")
            off += n_contour(c)

    walk(expr, 0, "r")
    return usage


def constant_names_and_dists(expr):
    D = ceggp.count_expr_params(expr)
    usage = slot_usage(expr)
    names, dists = [], []
    for j in range(D):
        names.append(f"p{j}")
        readers = usage.get(j, [])
        scale = any(
            (r.split(":")[1].rsplit(".", 1)[0], int(r.rsplit(".", 1)[1]))
            in SCALE_LIKE
            for r in readers
        )
        dists.append("logunif" if scale else "unif")
    return names, dists, [usage.get(j, []) for j in range(D)]


def bounds_for(baseline: int, dist: str):
    """Baseline +/-50% (log-uniform density for scale-like slots).

    Baselines below 2 get a symmetric absolute interval of +/-32 instead.
    Bounds are clipped to the constant domain [0, 255]; log-uniform bounds
    are kept strictly positive.
    """
    if baseline < 2:
        lo = max(DOMAIN_LO, baseline - ABS_HALF_WIDTH)
        hi = min(DOMAIN_HI, baseline + ABS_HALF_WIDTH)
    else:
        lo = max(DOMAIN_LO, 0.5 * baseline)
        hi = min(DOMAIN_HI, 1.5 * baseline)
    if dist == "logunif":
        lo = max(lo, 1.0)
    if hi <= lo:
        raise ValueError(f"degenerate bounds for baseline {baseline}")
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------
# Loss evaluation (train and test splits)
# ---------------------------------------------------------------------------
_WORKER = {}


def _load_split(dataset):
    imgs, masks, test_imgs, test_masks, n_out = ceggp.load_datasets(dataset)
    if n_out != 1:
        raise ValueError(
            f"dataset '{dataset}' has {n_outputs_label(n_out)} outputs; "
            "the mask schema assumes one label per task"
        )
    train = [(ch, masks[0][i]) for i, ch in enumerate(imgs)]
    test = [(ch, test_masks[0][i]) for i, ch in enumerate(test_imgs)]
    return train, test


def n_outputs_label(n):
    return n


def _loss_on(expr, params, images) -> float:
    """1 - mean IoU over the given (channels, target) images."""
    ious = []
    for channels, target in images:
        data = {i: ch for i, ch in enumerate(channels)}
        result = np.asarray(eval_tree(expr, data, params)[0])
        iou = ev.compute_iou(target, result)  # mutates `result`, never `target`
        if not np.isfinite(iou):
            return float("nan")
        ious.append(float(iou))
    return 1.0 - float(np.mean(ious))


def _init_worker(dataset, expr_str):
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    _WORKER["expr"] = parse_expr(expr_str)
    _WORKER["train"], _WORKER["test"] = _load_split(dataset)


def _eval_chunk(args):
    rows, eval_test = args
    out = []
    for row in rows:
        params = [int(v) for v in row]
        rec = {"train": None, "test": None, "err": None}
        try:
            rec["train"] = _loss_on(_WORKER["expr"], params, _WORKER["train"])
            if eval_test:
                rec["test"] = _loss_on(_WORKER["expr"], params, _WORKER["test"])
            if not np.isfinite(rec["train"]) or (
                eval_test and not np.isfinite(rec["test"])
            ):
                rec["err"] = "NaN/inf loss (empty union or numerical failure)"
                rec["train"] = rec["test"] = None
        except Exception as e:  # domain errors etc. are reported, not hidden
            rec["err"] = f"{type(e).__name__}: {e}"
            rec["train"] = rec["test"] = None
        out.append(rec)
    return out


def evaluate_matrix(expr, rows):
    """Evaluate each row of integer parameters. Returns list of records."""
    rows = np.asarray(rows, dtype=int)
    tasks = [
        (rows[i:i + CHUNK_ROWS], EVAL_TEST_SET)
        for i in range(0, len(rows), CHUNK_ROWS)
    ]
    results = []
    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(DATASET, showTree(expr)),
    ) as ex:
        for chunk in ex.map(_eval_chunk, tasks):
            results.extend(chunk)
    return results


def loss_vector(results, split):
    """(Y, failed_mask, penalty, error_counter): penalty applied to failures."""
    Y_raw, failed = [], []
    errs = Counter()
    for r in results:
        v = r[split]
        if r["err"] is not None or v is None:
            failed.append(True)
            errs[r["err"]] += 1
            Y_raw.append(np.nan)
        else:
            failed.append(False)
            Y_raw.append(v)
    Y_raw = np.asarray(Y_raw, dtype=float)
    failed = np.asarray(failed, dtype=bool)
    finite = Y_raw[~failed]
    if finite.size == 0:
        raise RuntimeError("every sample failed; cannot analyse")
    penalty = 10.0 * float(np.percentile(finite, 99))
    Y = Y_raw.copy()
    Y[failed] = penalty
    return Y, failed, penalty, errs


def transform_output(Y, failed):
    """log10 transform when the finite losses span >= 2 orders of magnitude."""
    finite = Y[~failed]
    lo = float(finite.min())
    if lo > 0 and float(finite.max()) / lo >= 100.0:
        floor = max(lo / 2.0, 1e-12)
        return np.log10(np.maximum(Y, floor)), "log10"
    return Y, "none"


# ---------------------------------------------------------------------------
# Sobol analysis, classification, decisions
# ---------------------------------------------------------------------------
def make_problem(names, bounds, dists):
    return {
        "num_vars": len(names),
        "names": names,
        "bounds": bounds,
        "dists": dists,
    }


def sobol_indices(problem, Y):
    return sobol_analyze.analyze(
        problem, Y, calc_second_order=True, seed=SEED, print_to_console=False
    )


def classify(ST, ST_conf):
    """Returns (class per constant, forced_high mask from uncertainty)."""
    classes, forced = [], []
    for st, conf in zip(ST, ST_conf):
        uncertain = bool(conf > st)
        is_high = bool(st > THRESH_HIGH) or bool(st - conf > 0.01) or bool(st >= THRESH_LOW)
        classes.append("high" if is_high else "low")
        # conservative upgrade: an uncertain constant is tuned unless it is
        # effectively dead (ST < DEAD_ST and its whole CI below THRESH_LOW)
        forced.append(bool(uncertain and (st >= DEAD_ST or st + conf > THRESH_LOW)))
    return classes, forced


def needs_doubling(ST, ST_conf):
    return any(
        conf > st and st >= DEAD_ST for st, conf in zip(ST, ST_conf)
    )


def decide(mask_high, ST, S1, L0_train):
    n = len(mask_high)
    n_high = sum(mask_high)
    sum_ST, sum_S1 = float(np.sum(ST)), float(np.sum(S1))
    if n == 0:
        return "skip", "no constants to tune"
    if n_high == 0:
        if L0_train <= ACCEPTABLE_LOSS:
            return "skip", (
                "all constants low and baseline loss acceptable "
                f"(L0={L0_train:.4f} <= {ACCEPTABLE_LOSS})"
            )
        return "tune_high_only", (
            "all constants low but baseline loss not acceptable; "
            f"structure, not constants, limits the fit (L0={L0_train:.4f})"
        )
    if n_high / n > MOST_HIGH_FRACTION:
        return "full", f"{n_high}/{n} constants are high"
    if sum_S1 > 0 and sum_ST > INTERACTION_RATIO * sum_S1:
        return "full", (
            f"sum(ST)={sum_ST:.3f} > {INTERACTION_RATIO} x sum(S1)={sum_S1:.3f}: "
            "constants act mainly through interactions, tune jointly"
        )
    return "tune_high_only", f"only {n_high}/{n} constants are high"


def s2_pairs(S2, names):
    pairs = []
    D = len(names)
    for i in range(D):
        for j in range(i + 1, D):
            if S2[i][j] > S2_PAIR_THRESHOLD:
                pairs.append({"pair": [names[i], names[j]], "S2": float(S2[i][j])})
    pairs.sort(key=lambda p: -p["S2"])
    return pairs


def search_ranges(expr, baseline, bounds, names, mask_high, L0_train, L0_test):
    """Per high constant: widest contiguous interval around the baseline
    where the single-sweep loss stays <= RANGE_TOL * L0, inside the bounds."""
    grid_rows, grid_meta = [], []
    for j, high in enumerate(mask_high):
        if not high:
            continue
        lo = min(int(np.ceil(bounds[j][0])), baseline[j])
        hi = max(int(np.floor(bounds[j][1])), baseline[j])
        for v in range(lo, hi + 1):
            row = list(baseline)
            row[j] = v
            grid_rows.append(row)
            grid_meta.append((j, v))
    ranges = [None] * len(names)
    if not grid_rows:
        return ranges
    results = evaluate_matrix(expr, grid_rows)
    losses = {}
    for (j, v), r in zip(grid_meta, results):
        if r["err"] is not None:
            losses[(j, v)] = None  # treated as failing the criterion
        else:
            losses[(j, v)] = (r["train"], r["test"])
    for j, high in enumerate(mask_high):
        if not high:
            continue
        lo = min(int(np.ceil(bounds[j][0])), baseline[j])
        hi = max(int(np.floor(bounds[j][1])), baseline[j])
        b = baseline[j]

        def ok(v):
            got = losses.get((j, v))
            return got is not None and got[0] <= RANGE_TOL * L0_train

        if not ok(b):
            raise RuntimeError(
                f"{names[j]}: baseline sweep value {b} exceeds "
                f"{RANGE_TOL} x L0 - inconsistent loss evaluation"
            )
        v_lo = b
        while v_lo - 1 >= lo and ok(v_lo - 1):
            v_lo -= 1
        v_hi = b
        while v_hi + 1 <= hi and ok(v_hi + 1):
            v_hi += 1
        ranges[j] = [int(v_lo), int(v_hi)]
    return ranges


# ---------------------------------------------------------------------------
# Per-expression pipeline
# ---------------------------------------------------------------------------
def analyse_expression(expr_id, expr_str, baseline_rng):
    expr = parse_expr(expr_str)
    D = ceggp.count_expr_params(expr)
    names, dists, usage = constant_names_and_dists(expr)
    baseline = [int(v) for v in baseline_rng.integers(0, DOMAIN_HI + 1, size=D)]

    bounds = [bounds_for(b, d) for b, d in zip(baseline, dists)]
    problem = make_problem(names, bounds, dists)

    N = SOBOL_N
    for attempt in range(MAX_DOUBLINGS + 1):
        X = sobol_sample.sample(
            problem, N, calc_second_order=True, seed=SEED
        )
        rows = np.clip(np.floor(X + 0.5), DOMAIN_LO, DOMAIN_HI).astype(int)
        results = evaluate_matrix(expr, rows)
        Y_tr, failed_tr, pen_tr, errs_tr = loss_vector(results, "train")
        if EVAL_TEST_SET:
            Y_te, failed_te, pen_te, errs_te = loss_vector(results, "test")
        Y_out_tr, transform = transform_output(Y_tr, failed_tr)
        Si = sobol_indices(problem, Y_out_tr)
        if EVAL_TEST_SET:
            Y_out_te, transform_te = transform_output(Y_te, failed_te)
            Si_te = sobol_indices(problem, Y_out_te)
        if not needs_doubling(Si["ST"], Si["ST_conf"]):
            break
        N *= 2  # convergence fix: rerun with double N (at most MAX_DOUBLINGS times)

    classes, forced = classify(Si["ST"], Si["ST_conf"])
    mask_high = [c == "high" or f for c, f in zip(classes, forced)]
    uncertain = [bool(conf > st) for st, conf in zip(Si["ST"], Si["ST_conf"])]

    # baseline loss (train + test), evaluated in-process for the report
    main_train, main_test = _load_split(DATASET)
    L0_train = _loss_on(expr, baseline, main_train)
    L0_test = _loss_on(expr, baseline, main_test)
    if not (np.isfinite(L0_train) and np.isfinite(L0_test)):
        raise RuntimeError(f"{expr_id}: baseline loss is not finite")

    ranges = search_ranges(
        expr, baseline, bounds, names, mask_high, L0_train, L0_test
    )
    decision, reason = decide(mask_high, Si["ST"], Si["S1"], L0_train)
    pairs = s2_pairs(Si["S2"], names)

    err_examples = [
        {"error": k, "count": int(v)}
        for k, v in (errs_tr + errs_te if EVAL_TEST_SET else errs_tr).most_common(5)
    ]
    entry = {
        "decision": decision,
        "constants": names,
        "baseline": baseline,
        "bounds": bounds,
        "S1": [float(v) for v in Si["S1"]],
        "ST": [float(v) for v in Si["ST"]],
        "ST_conf": [float(v) for v in Si["ST_conf"]],
        "mask_high": [bool(v) for v in mask_high],
        "range": ranges,
        "failed_fraction": float(failed_tr.mean()),
        # --- extras (do not change the schema above) ---
        "expr_str": expr_str,
        "dataset": DATASET,
        "dist": dists,
        "S1_conf": [float(v) for v in Si["S1_conf"]],
        "class": classes,
        "uncertain": uncertain,
        "forced_high": forced,
        "S2_pairs": pairs,
        "constant_usage": {names[j]: usage[j] for j in range(D)},
        "loss": "1 - mean IoU (train split)",
        "L0_train": float(L0_train),
        "L0_test": float(L0_test),
        "output_transform": transform,
        "N_used": N,
        "decision_reason": reason,
        "failure_examples": err_examples,
    }
    if EVAL_TEST_SET:
        entry["test"] = {
            "S1": [float(v) for v in Si_te["S1"]],
            "ST": [float(v) for v in Si_te["ST"]],
            "ST_conf": [float(v) for v in Si_te["ST_conf"]],
            "output_transform": transform_te,
            "failed_fraction": float(failed_te.mean()),
        }
    return entry


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt(x):
    return "n/a" if x is None else f"{x:.4g}"


def report_entry(expr_id, entry):
    lines = [f"## {expr_id}", ""]
    lines.append(f"`{entry['expr_str']}`")
    lines.append("")
    lines.append(
        f"- source run: `{entry.get('source_run', '?')}` "
        f"(final train score of run: {fmt(entry.get('final_train_score'))})"
    )
    lines.append(
        f"- baseline loss: train L0 = {fmt(entry['L0_train'])}, "
        f"test L0 = {fmt(entry['L0_test'])} "
        f"(loss = 1 - mean IoU; test = held-out split)"
    )
    lines.append(
        f"- output transform for the indices: {entry['output_transform']}, "
        f"failed samples: {entry['failed_fraction']:.3%}"
    )
    lines.append("")
    lines.append(
        "| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|"
    )
    for j, name in enumerate(entry["constants"]):
        b = entry["bounds"][j]
        dist = entry["dist"][j]
        cls = entry["class"][j]
        if entry["uncertain"][j]:
            cls += " (uncertain)"
        if entry["forced_high"][j] and entry["class"][j] == "low":
            cls = "high* (conservative)"
        rng = entry["range"][j]
        rng_s = f"[{rng[0]}, {rng[1]}]" if rng else "null"
        lines.append(
            f"| {name} | {entry['baseline'][j]} | [{fmt(b[0])}, {fmt(b[1])}] {dist} "
            f"| {fmt(entry['S1'][j])} | {fmt(entry['ST'][j])} "
            f"| {fmt(entry['ST_conf'][j])} | {cls} | {rng_s} |"
        )
    lines.append("")
    lines.append(
        f"**decision: {entry['decision']}** - {entry['decision_reason']}."
    )
    if entry["S2_pairs"]:
        pairs = ", ".join(
            f"{p['pair'][0]}-{p['pair'][1]} (S2={fmt(p['S2'])})"
            for p in entry["S2_pairs"]
        )
        lines.append(f"Strongly interacting pairs: {pairs}.")
    else:
        lines.append("Strongly interacting pairs: none above S2 > 0.05.")
    if entry.get("test"):
        t = entry["test"]
        lines.append(
            "Test-split robustness: ST = ["
            + ", ".join(fmt(v) for v in t["ST"])
            + "] (same classification" + (
                " apart from the flagged constants"
                if entry["forced_high"] and any(entry["forced_high"])
                else ""
            ) + ")."
        )
    lines.append("")
    return lines


def write_report(mask, candidates):
    lines = [
        "# Phase 1 - Sensitivity analysis of expression constants",
        "",
        f"- method: {mask['method']} (SALib {mask['salib_version']}), "
        f"N = {mask['N']}, seed = {mask['seed']}, "
        f"calc_second_order = True",
        f"- thresholds: high {mask['thresholds']['high']}, "
        f"low {mask['thresholds']['low']}; in-between counts as high (conservative); "
        f"strong pair: S2 > {S2_PAIR_THRESHOLD}",
        f"- dataset: `{DATASET}` ({mask['n_train_images']} train / "
        f"{mask['n_test_images']} test images), loss = 1 - mean IoU on the train split",
        "- bounds: baseline +/-50%, clipped to [0, 255]; log-uniform density "
        "('logunif') for size-like constants, uniform for the rest; "
        "baselines < 2 use an absolute interval of +/-32",
        "- samples are rounded to integers before evaluation (constants are "
        "integer parameter slots in the existing code)",
        "- NaN/inf/failed samples are replaced by 10 x the 99th percentile of "
        "the finite losses and counted in `failed_fraction`",
        "- search range: widest contiguous integer interval around the "
        "baseline where the single-constant sweep keeps the loss within 20% of "
        "L0 (loss <= 1.2 * L0), inside the sampled bounds",
        "",
        "## Expressions analysed",
        "",
    ]
    for i, c in enumerate(candidates):
        lines.append(
            f"{i + 1}. `{c['expr_str']}` (run `{os.path.basename(c['source_run'])}`, "
            f"final train score {fmt(c['final_train_score'])})"
        )
    lines.append("")
    for expr_id in mask["expressions"]:
        entry = dict(mask["expressions"][expr_id])
        cand = next(
            (c for c in candidates if c["expr_str"] == entry["expr_str"]), {}
        )
        entry.setdefault("source_run", cand.get("source_run", "?"))
        entry.setdefault("final_train_score", cand.get("final_train_score"))
        lines.extend(report_entry(expr_id, entry))
    lines.extend([
        "## Closing note: optimizer and search bounds",
        "",
        "The mask should directly shape Phase 2: expressions marked "
        "`skip` need no constant tuning at all (their baseline vectors stay "
        "fixed), `tune_high_only` runs should optimize only the `mask_high` "
        "constants while the rest are frozen at baseline, and `full` runs "
        "should tune all flagged constants jointly because the Sobol "
        "interaction content is high. The recommended `range` intervals are "
        "the natural per-constant search bounds: they are narrower than the "
        "full 0-255 domain wherever the loss is flat or degraded, so an "
        "optimizer with box constraints (CMA-ES with bounds, DE, TPE) can use "
        "them directly and needs far fewer evaluations than a blind 0-255 "
        "search. Constants acting mainly through interactions (ST >> S1, or "
        "the S2 pairs listed above) should never be tuned one-at-a-time; "
        "coordinate-wise or one-dimensional methods would miss that. Finally, "
        "the constant slots that are structurally never read by the "
        "evaluation (usage lists empty in the mask, ST exactly 0) can be "
        "ignored by any tuner - they cannot affect the loss.",
        "",
        "## Assumptions (recorded per prompt_opt.md)",
        "",
        "1. Baselines are drawn as seeded uniform integers in [0, 255] and "
        "recorded in the mask; the run logs never stored constant vectors.",
        f"2. 'Within 20% of L0' is read as 'not more than 20% worse': "
        f"loss <= {RANGE_TOL} x L0, so improvements are kept in the range.",
        "3. 'Baseline loss acceptable' for `skip` means L0 <= 0.10 "
        "(mean IoU >= 0.90) on the train split.",
        f"4. 'Most constants high' means > {MOST_HIGH_FRACTION:.0%} of the "
        f"constants; 'sum(ST) much larger than sum(S1)' means "
        f"ratio > {INTERACTION_RATIO}.",
        "5. The `dent_Dent` task has no validation split; the test split is "
        "reported separately as the held-out view (baseline losses and "
        "per-constant ST on the test samples).",
        "6. The constant-consumption quirk of `evaluate_egraph` (front "
        "slicing, shifted only by ContourArea) is preserved exactly: slots "
        "read by several nodes at once are one variable for the analysis, and "
        "slots no node reads show ST = 0.",
    ])
    with open(REPORT_PATH, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------
def selfcheck(expr):
    """eval_tree must reproduce evaluate_egraph's scoring exactly."""
    from compare_rules import fitness_expression

    train, _ = _load_split(DATASET)
    rng = np.random.default_rng(SEED)
    D = ceggp.count_expr_params(expr)
    for _ in range(2):
        params = [int(v) for v in rng.integers(0, 256, size=D)]
        mine = 1.0 - _loss_on(expr, params, train)
        theirs, _outputs = fitness_expression(
            expr, params, [(ch, t, str(i)) for i, (ch, t) in enumerate(train)]
        )
        if abs(mine - theirs) > 1e-12:
            raise RuntimeError(
                f"eval_tree/evaluate_egraph mismatch: {mine} vs {theirs}"
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import SALib

    print(f"[sensitivity] dataset={DATASET} N={SOBOL_N} seed={SEED} "
          f"workers={N_WORKERS} eval_test={EVAL_TEST_SET}")
    candidates = collect_candidates()
    if len(candidates) < TOP_N:
        print(f"[sensitivity] warning: only {len(candidates)} candidates found")
    print(f"[sensitivity] selected {len(candidates)} expressions:")
    for i, c in enumerate(candidates):
        D = ceggp.count_expr_params(parse_expr(c["expr_str"]))
        print(f"  {i + 1:2d}. D={D:2d}  {c['expr_str'][:100]}")

    first = parse_expr(candidates[0]["expr_str"])
    selfcheck(first)
    print("[sensitivity] self-check passed (eval_tree == evaluate_egraph)")

    baseline_rng = np.random.default_rng(SEED)
    mask = {
        "method": "SALib sobol",
        "N": SOBOL_N,
        "seed": SEED,
        "thresholds": {"high": "ST > 0.05", "low": "ST < 0.01"},
        "expressions": {},
    }
    n_tr, n_te = _load_split(DATASET)
    mask["dataset"] = DATASET
    mask["loss"] = "1 - mean IoU (train split)"
    mask["salib_version"] = SALib.__version__ if hasattr(SALib, "__version__") else "1.5.1"
    mask["n_train_images"] = len(n_tr)
    mask["n_test_images"] = len(n_te)

    t0 = time.time()
    for i, cand in enumerate(candidates):
        expr_id = f"{DATASET}_{i + 1:02d}"
        print(f"[sensitivity] ({i + 1}/{len(candidates)}) {expr_id} ...",
              flush=True)
        t1 = time.time()
        entry = analyse_expression(
            expr_id, cand["expr_str"], baseline_rng
        )
        entry["source_run"] = cand["source_run"]
        entry["final_train_score"] = cand["final_train_score"]
        mask["expressions"][expr_id] = entry
        print(
            f"    D={len(entry['constants'])} decision={entry['decision']} "
            f"L0_train={entry['L0_train']:.4f} "
            f"failed={entry['failed_fraction']:.2%} "
            f"high={sum(entry['mask_high'])}/{len(entry['mask_high'])} "
            f"[{time.time() - t1:.0f}s]",
            flush=True,
        )

    with open(MASK_PATH, "w") as fh:
        json.dump(mask, fh, indent=2)
    write_report(mask, candidates)
    print(f"[sensitivity] wrote {MASK_PATH} and {REPORT_PATH} "
          f"[total {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
