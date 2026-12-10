#!/usr/bin/env python3
"""Deterministic observational search for short image-expression equivalences.

The search operates on the Expr grammar and calls the same f_* implementation
functions used by evaluate.evaluate_egraph. Parameters remain external, as in
the project evaluator. See docs/rules_stage0.md for the parameter-flow caveat.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import random
import scipy
import skimage
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

import evaluate as ev
from expr import *


SEED = 20261203
DEFAULT_DATASETS = (
    "dent",
    "dent_Conjonctif",
    "dent_Dent",
    "dent_Desmodonte",
    "dent_Epithelium",
    "dent_os",
    "melanoma",
)

# Parameter codes for effective evaluator behavior: odd kernels 3/5/7/9,
# morphology shapes, threshold modes/values, and a few other encoded values.
PARAM_PAIRS = (
    (0, 64),
    (5, 128),
    (23, 192),
    (41, 64),
    (128, 128),
    (192, 192),
)
PARAM_CONTEXTS = tuple(
    tuple((pair * 8)[offset : offset + 8])
    for pair in PARAM_PAIRS
    for offset in range(4)
)
PARAM_CONTEXTS = tuple(dict.fromkeys(PARAM_CONTEXTS))


@dataclass
class ImageCase:
    name: str
    domain: str  # "binary", "grayscale", or "real"
    image: np.ndarray
    independent: np.ndarray | None = None


@dataclass
class Candidate:
    expr: Expr
    size: int
    digest: str
    binary_digest: str
    interior_digests: dict[int, str]
    outputs: list[np.ndarray]
    test_count: int


def _function_table() -> dict[type, Any]:
    return {
        Add: ev.f_add,
        Sub: ev.f_sub,
        Exp: ev.f_exp,
        Log: ev.f_log,
        Erode: ev.f_erode,
        Dilate: ev.f_dilate,
        Open: ev.f_open,
        Close: ev.f_close,
        MorphGradient: ev.f_morph_gradient,
        MorphTopHat: ev.f_morph_top_hat,
        MorphBlackHat: ev.f_morph_black_hat,
        FillHoles: ev.f_fill_holes,
        RemoveSmallHoles: ev.f_remove_small_holes,
        RemoveSmallObjects: ev.f_remove_small_objects,
        MedianBlur: ev.f_median_blur,
        GaussianBlur: ev.f_gaussian_blur,
        Laplacian: ev.f_laplacian,
        Sobel: ev.f_sobel,
        RobertCross: ev.f_robert_cross,
        Canny: ev.f_canny,
        Sharpen: ev.f_sharpen,
        Kirsch: ev.f_kirsch,
        Embossing: ev.f_embossing,
        Pyr: ev.f_pyr,
        Denoizing: ev.f_denoizing,
        AbsoluteDifference: ev.f_absolute_difference,
        AbsoluteDifference2: ev.f_absolute_difference2,
        RelativeDifference: ev.f_relative_difference,
        FluoTopHat: ev.f_fluo_top_hat,
        GaborFilter: ev.f_gabor_filter,
        DistanceTransform: ev.f_distance_transform,
        DistanceTransformAndThresh: ev.f_distance_transform_and_thresh,
        Threshold: ev.f_threshold,
        ThresholdAt1: ev.f_threshold_at_1,
        BinaryInRange: ev.f_binary_in_range,
        InRange: ev.f_in_range,
        BitwiseAnd: ev.f_bitwise_and,
        BitwiseAndMask: ev.f_bitwise_and_mask,
        BitwiseNot: ev.f_bitwise_not,
        BitwiseOr: ev.f_bitwise_or,
        BitwiseXor: ev.f_bitwise_xor,
        SquareRoot: ev.f_square_root,
        Square: ev.f_square,
        Min: ev.f_min,
        Max: ev.f_max,
        Mean: ev.f_mean,
        ThresholdOtsu: ev.f_threshold_otsu,
        ContourArea: ev.f_contour_area,
        CLAHE: ev.f_clahe,
        AdaptiveThreshold: ev.f_adaptive_threshold,
        LocalBinaryPattern: ev.f_local_binary_pattern,
        ContourContrast: ev.f_contour_contrast,
        ContourDissimilarity: ev.f_contour_dissimilarity,
        ContourHomogeneity: ev.f_contour_homogeneity,
        ContourASM: ev.f_contour_ASM,
        ContourEnergy: ev.f_contour_energy,
        ContourCorrelation: ev.f_contour_correlation,
        BilateralFilter: ev.f_bilateral_filter,
    }


FUNCTIONS = _function_table()
BINARY_TYPES = {
    Add,
    Sub,
    AbsoluteDifference2,
    BitwiseAnd,
    BitwiseAndMask,
    BitwiseOr,
    BitwiseXor,
    Min,
    Max,
    Mean,
}


def eval_tree(expr: Expr, data: dict[int, np.ndarray], params: list[int]):
    """Mirror evaluate_egraph's parameter passing and invoke its f_* calls."""
    if isinstance(expr, Var):
        return data[expr.idx], params

    cls = type(expr)
    child_exprs = children(expr)
    param_count = number_of_consts(expr)
    const_params = params[:param_count]

    if cls in BINARY_TYPES:
        left, params = eval_tree(child_exprs[0], data, params)
        right, params = eval_tree(child_exprs[1], data, params)
        return FUNCTIONS[cls]([left, right], const_params), params

    # evaluate_egraph slices the external list only for ContourArea. For all
    # other operators it computes an unused tail and recurses with the original.
    child_params = params[1:] if cls is ContourArea else params
    child, params = eval_tree(child_exprs[0], data, child_params)
    return FUNCTIONS[cls]([child], const_params), params


def format_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return f"X{expr.idx}"
    args = [format_expr(c) for c in children(expr)]
    return f"{type(expr).__name__}({', '.join(args)})"


def expr_size(expr: Expr) -> int:
    return (0 if isinstance(expr, Var) else 1) + sum(
        expr_size(c) for c in children(expr)
    )


def unary_operators() -> list[type]:
    return sorted(
        (
            cls
            for cls in get_args(Expr)
            if cls not in BINARY_TYPES
            and cls is not Var
            and len(fields(cls)) == 1
        ),
        key=lambda c: c.__name__,
    )


def binary_operators() -> list[type]:
    return sorted(BINARY_TYPES, key=lambda c: c.__name__)


def make_suite(datasets: tuple[str, ...], real_per_dataset: int) -> list[ImageCase]:
    rng = np.random.default_rng(SEED)
    cases: list[ImageCase] = []
    for size, label in ((7, "7"), (16, "16")):
        cases.append(
            ImageCase(
                f"binary-noise-{label}",
                "binary",
                (rng.integers(0, 2, (size, size), dtype=np.uint8) * 255),
            )
        )
    cases.extend(
        [
            ImageCase("binary-zero-7", "binary", np.zeros((7, 7), np.uint8)),
            ImageCase("binary-ones-16", "binary", np.full((16, 16), 255, np.uint8)),
            ImageCase(
                "binary-checker-16",
                "binary",
                ((np.indices((16, 16)).sum(axis=0) % 2) * 255).astype(np.uint8),
            ),
            ImageCase(
                "binary-single-pixel-7",
                "binary",
                np.pad(np.array([[255]], np.uint8), 3),
            ),
        ]
    )
    cases.extend(
        [
            ImageCase(
                "gray-noise-7",
                "grayscale",
                rng.integers(0, 256, (7, 7), dtype=np.uint8),
            ),
            ImageCase(
                "gray-noise-16",
                "grayscale",
                rng.integers(0, 256, (16, 16), dtype=np.uint8),
            ),
            ImageCase("gray-zero-7", "grayscale", np.zeros((7, 7), np.uint8)),
            ImageCase("gray-ones-16", "grayscale", np.full((16, 16), 255, np.uint8)),
            ImageCase(
                "gray-gradient-16",
                "grayscale",
                np.tile(np.arange(16, dtype=np.uint8) * 17, (16, 1)),
            ),
            ImageCase(
                "gray-checker-16",
                "grayscale",
                np.where(np.indices((16, 16)).sum(axis=0) % 2, 255, 0).astype(np.uint8),
            ),
            ImageCase(
                "gray-thin-line-16",
                "grayscale",
                np.pad(np.full((1, 12), 255, np.uint8), ((7, 8), (2, 2))),
            ),
        ]
    )

    for dataset in datasets:
        csv_path = Path("datasets") / dataset / "dataset.csv"
        if not csv_path.exists():
            continue
        frame = pd.read_csv(csv_path, sep=";")
        if "input" not in frame or "set" not in frame:
            continue
        inputs = frame.loc[frame["set"] == "training", "input"].dropna().tolist()
        if not inputs:
            inputs = frame["input"].dropna().tolist()
        if not inputs:
            continue
        chosen = sorted(rng.choice(inputs, min(real_per_dataset, len(inputs)), replace=False))
        for ix, relative in enumerate(chosen):
            image_path = csv_path.parent / str(relative)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.resize(image, (0, 0), fx=0.1, fy=0.1)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            scale = min(1.0, 32 / max(h, w))
            if scale < 1:
                gray = cv2.resize(
                    gray,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                )
            cases.append(ImageCase(f"real:{dataset}:{ix}", "real", gray))
    for case in cases:
        seed = int.from_bytes(
            hashlib.sha256(case.name.encode("utf-8")).digest()[:8], "little"
        ) ^ SEED
        secondary_rng = np.random.default_rng(seed)
        if case.domain == "binary":
            case.independent = (
                secondary_rng.integers(0, 2, case.image.shape, dtype=np.uint8) * 255
            )
        else:
            case.independent = secondary_rng.integers(
                0, 256, case.image.shape, dtype=np.uint8
            )
    return cases


def _array_digest(hasher, array: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(array)
    hasher.update(str(contiguous.shape).encode())
    hasher.update(contiguous.dtype.str.encode())
    hasher.update(contiguous.tobytes())


def evaluate_outputs(
    expr: Expr, cases: list[ImageCase]
) -> tuple[list[np.ndarray], str, str, dict[int, str]]:
    outputs: list[np.ndarray] = []
    full_hash = hashlib.sha256()
    binary_hash = hashlib.sha256()
    interior_hashes = {band: hashlib.sha256() for band in range(1, 5)}
    for params in PARAM_CONTEXTS:
        for case in cases:
            for secondary in (
                case.image,
                np.zeros_like(case.image),
                np.full_like(case.image, 255),
                case.independent,
            ):
                result, _ = eval_tree(
                    expr, {0: case.image, 1: secondary}, list(params)
                )
                result = np.asarray(result)
                outputs.append(result.copy())
                _array_digest(full_hash, result)
                if case.domain == "binary":
                    _array_digest(binary_hash, result)
                for band, hasher in interior_hashes.items():
                    if (
                        result.ndim >= 2
                        and result.shape[0] > 2 * band
                        and result.shape[1] > 2 * band
                    ):
                        interior = result[band:-band, band:-band, ...]
                    else:
                        interior = result
                    _array_digest(hasher, interior)
    return (
        outputs,
        full_hash.hexdigest(),
        binary_hash.hexdigest(),
        {band: h.hexdigest() for band, h in interior_hashes.items()},
    )


def max_diff(a: list[np.ndarray], b: list[np.ndarray]) -> int:
    result = 0
    for left, right in zip(a, b):
        if left.shape != right.shape:
            return 255
        if left.size:
            result = max(
                result,
                int(
                    np.max(
                        np.abs(left.astype(np.int16) - right.astype(np.int16))
                    )
                ),
            )
    return result


def first_counterexample(
    a: list[np.ndarray], b: list[np.ndarray], cases: list[ImageCase]
) -> str:
    n_per_context = len(cases) * 4
    mode_names = ("same", "zero", "ones", "independent")
    for output_ix, (left, right) in enumerate(zip(a, b)):
        if left.shape != right.shape or not np.array_equal(left, right):
            case_ix = (output_ix % n_per_context) // 4
            mode = mode_names[output_ix % 4]
            return (
                f"{cases[case_ix].name}:{mode} "
                f"(param-context {output_ix // n_per_context})"
            )
    return ""


def binary_outputs(
    expr: Expr, cases: list[ImageCase]
) -> tuple[list[np.ndarray], str, str, dict[int, str]]:
    """Same test vector as unary candidates, including independent rhs images."""
    return evaluate_outputs(expr, cases)


def build_expr(op: type, child: Expr) -> Expr:
    return op(child)


def build_binary(op: type, left: Expr, right: Expr) -> Expr:
    return op(left, right)


def sample_cgp_operator_frequency(seed: int = SEED, individuals: int = 250) -> dict[str, int]:
    """Approximate CGP root-operator frequency under the real grammar sampler."""
    rng = random.Random(seed)
    ops = unary_operators() + binary_operators()
    counts: dict[str, int] = {}
    for _ in range(individuals):
        ids = [Var(i) for i in range(6)]
        for _node in range(30):
            op = rng.choice(ops)
            fields_count = len(fields(op))
            cs = [rng.choice(ids) for _ in range(fields_count)]
            node = op(*cs)
            ids.append(node)
        root = rng.choice(ids[6:])
        if not isinstance(root, Var):
            name = type(root).__name__
            counts[name] = counts.get(name, 0) + 1
    return counts


def discover(cases: list[ImageCase], max_size: int, max_candidates: int):
    results: list[dict[str, Any]] = []
    counts: dict[int, dict[str, int]] = {}
    all_seen: dict[str, Candidate] = {}
    binary_seen: dict[str, Candidate] = {}
    interior_seen: dict[tuple[int, str], Candidate] = {}
    operator_frequency = sample_cgp_operator_frequency()
    unary_ops = unary_operators()

    base_outputs, base_digest, base_binary, base_interior = evaluate_outputs(
        Var(0), cases
    )
    base = Candidate(
        Var(0),
        0,
        base_digest,
        base_binary,
        base_interior,
        [],
        len(base_outputs),
    )
    frontier = [base]
    all_seen[base_digest] = base
    binary_seen[base_binary] = base
    for band, digest in base_interior.items():
        interior_seen[(band, digest)] = base

    def compare_and_record(
        candidate: Candidate,
        prior: Candidate,
        kind: str,
        band=0,
        approx_tolerance=1,
    ):
        prior_outs, _, _, _ = evaluate_outputs(prior.expr, cases)
        actual_diff = max_diff(candidate.outputs, prior_outs)
        counterexample = first_counterexample(candidate.outputs, prior_outs, cases)
        if kind == "exact-interior" and 0 < actual_diff <= approx_tolerance:
            kind = "approx"
        lhs, rhs = candidate, prior
        if lhs.size < rhs.size:
            lhs, rhs = rhs, lhs
        results.append(
            {
                "lhs": format_expr(lhs.expr),
                "rhs": format_expr(rhs.expr),
                "class": kind,
                "conditions": (
                    "binary inputs only; tested parameter contexts"
                    if kind == "exact-binary"
                    else f"all domains equal outside {band}-pixel border; tested parameter contexts"
                    if kind == "exact-interior"
                    else f"max abs diff <= {approx_tolerance} on tested suite/contexts"
                    if kind == "approx"
                    else "all tested binary/grayscale/real uint8 inputs; parameter contexts"
                ),
                "#tests": candidate.test_count,
                "max_diff": actual_diff,
                "size_reduction": lhs.size - rhs.size,
                "counterexample": counterexample,
                "_lhs_size": lhs.size,
                "_rhs_size": rhs.size,
                "_frequency": operator_frequency.get(type(lhs.expr).__name__, 0),
            }
        )

    for size in range(1, max_size + 1):
        generated = 0
        skipped_errors = 0
        truncated = False
        next_frontier: list[Candidate] = []
        candidates: list[Expr] = []

        if size == 1:
            candidates.extend(build_expr(op, Var(0)) for op in unary_ops)
            # Binary grammar probes: same variable and one constant-image side
            # (zero/ones are provided as Var(1) by binary_outputs).
            for op in binary_operators():
                candidates.append(build_binary(op, Var(0), Var(0)))
                candidates.append(build_binary(op, Var(0), Var(1)))
                candidates.append(build_binary(op, Var(1), Var(0)))
        else:
            for child in frontier:
                for op in unary_ops:
                    candidates.append(build_expr(op, child.expr))
                    if len(candidates) >= max_candidates:
                        truncated = True
                        break
                if truncated:
                    break

        for expr in candidates:
            if generated >= max_candidates:
                truncated = True
                break
            generated += 1
            try:
                outputs, digest, binary_digest, interior_digests = evaluate_outputs(
                    expr, cases
                )
                test_count = len(outputs)
            except Exception:
                skipped_errors += 1
                continue

            candidate = Candidate(
                expr=expr,
                size=expr_size(expr),
                digest=digest,
                binary_digest=binary_digest,
                interior_digests=interior_digests,
                outputs=outputs,
                test_count=test_count,
            )
            prior = all_seen.get(digest)
            if prior is not None:
                compare_and_record(candidate, prior, "exact-all")
                continue

            if binary_digest:
                binary_prior = binary_seen.get(binary_digest)
                if binary_prior is not None and candidate.digest != binary_prior.digest:
                    compare_and_record(candidate, binary_prior, "exact-binary")

            interior_match = None
            for band, interior_digest in interior_digests.items():
                found = interior_seen.get((band, interior_digest))
                if found is not None:
                    interior_match = (band, found)
                    break
            if interior_match is not None:
                band, found = interior_match
                compare_and_record(candidate, found, "exact-interior", band)

            # Only signatures/metadata are required for later pruning. Keeping
            # every full image-output bundle would multiply memory by the
            # number of unique expressions.
            candidate.outputs = []
            all_seen[digest] = candidate
            if binary_digest:
                binary_seen.setdefault(binary_digest, candidate)
            for band, interior_digest in interior_digests.items():
                interior_seen.setdefault((band, interior_digest), candidate)
            next_frontier.append(candidate)

        counts[size] = {
            "candidates": generated,
            "unique_frontier": len(next_frontier),
            "skipped_errors": skipped_errors,
            "truncated": int(truncated),
        }
        print(
            f"size={size}: generated={generated}, "
            f"unique signatures={len(next_frontier)}, "
            f"errors={skipped_errors}, truncated={truncated}"
        )
        frontier = next_frontier
        if not frontier:
            break
    return results, counts


def negative_probes(cases: list[ImageCase]) -> list[dict[str, str]]:
    """Run selected textbook-like near misses against actual evaluator calls."""
    x = Var(0)
    probes = [
        (
            "MedianBlur(MedianBlur(x)) = MedianBlur(x)",
            MedianBlur(MedianBlur(x)),
            MedianBlur(x),
            [23, 128, 0, 0, 0, 0, 0, 0],
        ),
        (
            "GaussianBlur(GaussianBlur(x)) = GaussianBlur(x)",
            GaussianBlur(GaussianBlur(x)),
            GaussianBlur(x),
            [23, 128, 0, 0, 0, 0, 0, 0],
        ),
        (
            "Dilate(Dilate(x)) = Dilate(x)",
            Dilate(Dilate(x)),
            Dilate(x),
            [23, 128, 0, 0, 0, 0, 0, 0],
        ),
        (
            "Threshold(GaussianBlur(x)) = GaussianBlur(Threshold(x))",
            Threshold(GaussianBlur(x)),
            GaussianBlur(Threshold(x)),
            [0, 128, 0, 0, 0, 0, 0, 0],
        ),
    ]
    negatives = []
    for name, lhs, rhs, params in probes:
        for case in cases:
            try:
                a, _ = eval_tree(lhs, {0: case.image}, params)
                b, _ = eval_tree(rhs, {0: case.image}, params)
            except Exception as exc:
                negatives.append(
                    {
                        "hypothesis": name,
                        "result": "not evaluable",
                        "counterexample": f"{case.name}: {type(exc).__name__}: {exc}",
                    }
                )
                break
            if a.shape != b.shape or not np.array_equal(a, b):
                diff = int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16))))
                negatives.append(
                    {
                        "hypothesis": name,
                        "result": "refuted",
                        "counterexample": f"{case.name}, params={params}, max_abs_diff={diff}",
                    }
                )
                break
        else:
            negatives.append(
                {
                    "hypothesis": name,
                    "result": "no counterexample in this suite",
                    "counterexample": "",
                }
            )
    return negatives


def write_reports(results, counts, cases, negatives, csv_path, md_path):
    columns = [
        "lhs",
        "rhs",
        "class",
        "conditions",
        "#tests",
        "max_diff",
        "size_reduction",
        "counterexample",
    ]
    dedup = {}
    for row in results:
        key = (row["lhs"], row["rhs"], row["class"], row["conditions"])
        if key not in dedup or row["size_reduction"] > dedup[key]["size_reduction"]:
            dedup[key] = row
    rows = sorted(
        dedup.values(),
        key=lambda r: (
            -r["size_reduction"],
            -r.get("_frequency", 0),
            r["lhs"],
            r["rhs"],
        ),
    )
    class_counts = {}
    for row in rows:
        class_counts[row["class"]] = class_counts.get(row["class"], 0) + 1
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})

    lines = [
        "# Observational equivalence search",
        "",
        f"Seed: `{SEED}`. Domains: grayscale uint8 and binary uint8, kept separate.",
        f"Environment: Python `{platform.python_version()}`, NumPy `{np.__version__}`, "
        f"OpenCV `{cv2.__version__}`, SciPy `{scipy.__version__}`, "
        f"scikit-image `{skimage.__version__}`.",
        "Signatures hash outputs from the evaluator's `f_*` functions across all listed inputs and parameter contexts.",
        "Operator parameters are external; the script mirrors `evaluate_egraph`'s current prefix/slicing behavior.",
        "",
        "## Test suite",
        "",
        f"- {sum(c.domain == 'binary' for c in cases)} binary inputs",
        f"- {sum(c.domain == 'grayscale' for c in cases)} synthetic grayscale inputs",
        f"- {sum(c.domain == 'real' for c in cases)} real-image grayscale inputs",
        f"- {len(PARAM_CONTEXTS)} parameter contexts for unary programs",
        "- Binary operands are also challenged with an independent binary image; grayscale operands with an independent grayscale image, in addition to same/zero/255 cases.",
        "- Parameter codes cover effective odd kernels 3/5/7/9 plus larger sizes, morphology shapes, and threshold values/modes.",
        "- Real inputs: one deterministic training image per manifest, converted to grayscale and resized to at most 32×32.",
        "",
        "## Enumeration counts",
        "",
        "| Operator nodes | Candidates attempted | Unique signatures expanded | Errors | Truncated |",
        "|---:|---:|---:|---:|---:|",
    ]
    for size, c in counts.items():
        lines.append(
            f"| {size} | {c['candidates']} | {c['unique_frontier']} | "
            f"{c['skipped_errors']} | {'yes' if c['truncated'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "Observed pair counts: "
            + ", ".join(
                f"{label}={class_counts.get(label, 0)}"
                for label in (
                    "exact-all",
                    "exact-binary",
                    "exact-interior",
                    "approx",
                )
            )
            + ".",
            "",
        ]
    )
    lines.extend(
        [
            "",
            "## Equivalences",
            "",
            "Candidates are ranked by node reduction, then sampled CGP root-operator frequency. "
            "This frequency is a structural estimate, not a measured runtime hit rate.",
            "",
        ]
    )
    if rows:
        lines.extend(
            [
                "| LHS | RHS | Class | Conditions | Tests | Max diff | Reduction | Counterexample |",
                "|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['lhs']}` | `{r['rhs']}` | {r['class']} | {r['conditions']} | "
                f"{r['#tests']} | {r['max_diff']} | {r['size_reduction']} | "
                f"{r['counterexample'] or '—'} |"
            )
    else:
        lines.append("No duplicate signatures were found within the enumerated/capped search.")
    lines.extend(
        [
            "",
            "## Negative results / near misses",
            "",
            "| Hypothesis | Result | Counterexample |",
            "|---|---|---|",
        ]
    )
    for n in negatives:
        lines.append(f"| `{n['hypothesis']}` | {n['result']} | {n['counterexample'] or '—'} |")
    lines.extend(
        [
            "",
            "## Scope limits",
            "",
            "- Search covers unary chains and unary wrappers around size-1 binary roots with equal-variable/constant-image operands. It does not enumerate arbitrary nested binary trees.",
            "- The configured per-size candidate cap is reported above; rows from a truncated level are not an exhaustive grammar result.",
            "- Many observed groups are degenerate output coincidences (for example constant-zero signatures) and are discovery evidence only, not rules to install without broader validation.",
            "- `exact-all` means exact across the listed images and sampled parameter contexts; it is not a proof over all parameter values.",
            "- Parameter composition/generalization is not attempted: the requested parameter-aware rule extension was declined, and evaluator parameters are not attached to operator nodes.",
            "- Exact-on-tests is observational evidence, not a proof over all possible uint8 images.",
        ]
    )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=list(DEFAULT_DATASETS))
    parser.add_argument("--real-per-dataset", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=4)
    parser.add_argument("--max-candidates-per-size", type=int, default=3000)
    parser.add_argument("--csv", type=Path, default=Path("reports/equivalences.csv"))
    parser.add_argument("--md", type=Path, default=Path("reports/equivalences.md"))
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    cases = make_suite(tuple(args.datasets), args.real_per_dataset)
    print(f"test images: {len(cases)}; parameter contexts: {len(PARAM_CONTEXTS)}")
    results, counts = discover(cases, args.max_size, args.max_candidates_per_size)
    negatives = negative_probes(cases)
    write_reports(results, counts, cases, negatives, args.csv, args.md)
    print(f"wrote {args.md} and {args.csv}; equivalence rows={len(results)}")


if __name__ == "__main__":
    main()
