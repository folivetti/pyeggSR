"""Shared helpers for the study runners (metrics, W2S loading, result protocol).

Both methods are scored with the same metrics:

  segmentation   - the systems' own final test fitness. Both pyeggSR and pyCGP
                   use the identical formula: mean IoU per (image, label) pair,
                   sorted descending and weighted by (rank+1)^2.
  reconstruction - 1 - MSE / 255^2 per image, same rank-weighted aggregation,
                   plus PSNR / SSIM reported alongside.

Every runner prints a single line "STUDY_RESULT {json}" that run_studies.py
parses; everything else on stdout is treated as the run log.
"""

import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

RESULT_PREFIX = "STUDY_RESULT "


def emit_result(**kwargs):
    print(RESULT_PREFIX + json.dumps(kwargs), flush=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def iou_score(y_true, y_pred):
    """The project-wide IoU convention (evaluate.compute_iou)."""
    from evaluate import compute_iou

    return float(compute_iou(np.asarray(y_true), np.asarray(y_pred).copy()))


def recon_score(y_true, y_pred):
    """1 - normalized MSE in [0, 1] on the target's grid (1 = identical)."""
    import cv2

    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if p.shape[:2] != t.shape[:2]:  # e.g. SR: upscale the prediction
        p = cv2.resize(p, (t.shape[1], t.shape[0]))
    mse = float(np.mean((t - p) ** 2))
    return 1.0 - mse / (255.0 ** 2)


def psnr(y_true, y_pred):
    import cv2

    t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if p.shape[:2] != t.shape[:2]:
        p = cv2.resize(p, (t.shape[1], t.shape[0]))
    mse = float(np.mean((t - p) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def ssim(y_true, y_pred):
    import cv2
    from skimage.metrics import structural_similarity

    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    if p.shape[:2] != t.shape[:2]:
        p = cv2.resize(p, (t.shape[1], t.shape[0]))
    if t.ndim == 3:
        return float(structural_similarity(t, p, channel_axis=2, data_range=255))
    return float(structural_similarity(t, p, data_range=255))


def reconstruction_metrics(y_true, y_pred):
    """Standard W2S image metrics after mapping prediction onto target grid."""
    return {
        "psnr": psnr(y_true, y_pred),
        "ssim": ssim(y_true, y_pred),
        "normalized_mse_fitness": recon_score(y_true, y_pred),
    }


def rank_weighted(scores):
    """(i+1)^2 rank weighting over descending scores - the shared formula of
    ceggp.calc_score / calc_test_score and pycgp MaskEvaluator.evaluate."""
    vals = sorted((float(s) for s in scores), reverse=True)
    fit = 0.0
    div = 0.0
    for i, v in enumerate(vals):
        fit += v * (i + 1) * (i + 1)
        div += (i + 1) * (i + 1)
    return fit / div if div else 0.0


# ---------------------------------------------------------------------------
# W2S (reconstruction) data loading
# ---------------------------------------------------------------------------
def load_w2s(root, task="denoise", max_images=24, seed=42):
    """(train, test) lists of (channels, target) pairs from datasets/w2s.

    Manifest prepared by prepare_w2s.py: dataset.csv with columns
    'set;input;target'. 'denoise' targets the noise-free widefield image,
    'sr' the HR SIM image (predictions are resized to the target grid).
    """
    import cv2
    import pandas as pd

    frame = pd.read_csv(os.path.join(root, "dataset.csv"), sep=";")
    splits = {"training": [], "testing": []}
    selected_rows = []
    for split in splits:
        rows = frame[frame["set"] == split]
        if max_images and len(rows) > max_images:
            rows = rows.sample(n=max_images, random_state=seed).sort_index()
        selected_rows.extend((split, row) for _, row in rows.iterrows())
    for split, row in selected_rows:
        # W2S samples are single-channel microscopy frames. Keep them single
        # channel rather than deriving color spaces from grayscale data.
        image = cv2.imread(
            os.path.join(root, str(row["input"])), cv2.IMREAD_GRAYSCALE
        )
        target = cv2.imread(os.path.join(root, str(row["target"])), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"W2S input not readable: {row['input']}")
        if target is None:
            raise FileNotFoundError(f"W2S target not readable: {row['target']}")
        splits[split].append(([image], target))
    if not splits["training"] or not splits["testing"]:
        raise ValueError("W2S dataset manifest needs training and testing rows")
    return splits["training"], splits["testing"]


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------
def dataset_task(manifest):
    import pandas as pd

    cols = [c.lower() for c in pd.read_csv(manifest, sep=";", nrows=0).columns]
    if any(c.startswith("label") for c in cols):
        return "segmentation"
    if "target" in cols:
        return "reconstruction"
    raise ValueError(f"{manifest}: neither label nor target columns")
