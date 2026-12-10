#!/usr/bin/env python3
"""Prepare paired W2S normalized NPY files for the study runners.

The W2S GitHub repository contains normalized images under
``data/normalized/{avg1,avg400,sim}``. By default this exports the noisy
single-capture widefield ``avg1`` -> low-noise ``avg400`` denoising task into
``datasets/w2s``. Use ``--target-set sim`` to build a widefield -> SIM target
task instead (the current GP operators do not perform true super-resolution;
predictions are resized for the reconstruction metrics).

Example:
    python study_runners/prepare_w2s.py \
        --source baselines/w2s/data/normalized
"""

import argparse
import csv
import os
import random

import cv2
import numpy as np

W2S_MEAN = 154.535390853
W2S_STD = 66.02846351802853


def image_to_uint8(path, mean=W2S_MEAN, std=W2S_STD):
    arr = np.load(path, allow_pickle=False)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected grayscale 2-D image, got {arr.shape}")
    # IVRL/W2S stores the normalized NPY data in z-score space. The reported
    # reference widefield statistics are required to restore the 8-bit
    # intensity range used by the image operators and metrics.
    arr = np.nan_to_num(arr.astype(np.float32), copy=False)
    arr = arr * float(std) + float(mean)
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="baselines/w2s/data/normalized")
    ap.add_argument("--output", default="datasets/w2s")
    ap.add_argument("--input-set", default="avg1")
    ap.add_argument("--target-set", default="avg400")
    ap.add_argument("--mean", type=float, default=W2S_MEAN,
                    help="W2S inverse-normalization mean")
    ap.add_argument("--std", type=float, default=W2S_STD,
                    help="W2S inverse-normalization standard deviation")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                    help="allow replacing the existing dataset manifest/images")
    args = ap.parse_args()

    if not 0.0 < args.test_fraction < 1.0:
        ap.error("--test-fraction must be between 0 and 1")
    input_dir = os.path.join(args.source, args.input_set)
    target_dir = os.path.join(args.source, args.target_set)
    if not os.path.isdir(input_dir) or not os.path.isdir(target_dir):
        ap.error(
            "W2S normalized data missing; expected directories "
            f"{input_dir!r} and {target_dir!r}. Clone IVRL/w2s and include "
            "data/normalized."
        )

    manifest = os.path.join(args.output, "dataset.csv")
    if os.path.exists(manifest) and not args.force:
        ap.error(f"{manifest} already exists; choose another --output or use --force")

    input_files = {
        os.path.splitext(name)[0]: os.path.join(input_dir, name)
        for name in os.listdir(input_dir) if name.lower().endswith(".npy")
    }
    target_files = {
        os.path.splitext(name)[0]: os.path.join(target_dir, name)
        for name in os.listdir(target_dir) if name.lower().endswith(".npy")
    }
    stems = sorted(input_files.keys() & target_files.keys())
    if not stems:
        ap.error(f"no matching NPY stems in {input_dir} and {target_dir}")

    # Keep all wavelength/sample variants with the same leading specimen ID
    # on one side of the split to avoid closely related train/test leakage.
    groups = sorted({stem.split("_", 1)[0] for stem in stems})
    random.Random(args.seed).shuffle(groups)
    n_test = min(len(groups) - 1, max(1, round(len(groups) * args.test_fraction)))
    test_groups = set(groups[:n_test])

    os.makedirs(os.path.join(args.output, "inputs"), exist_ok=True)
    os.makedirs(os.path.join(args.output, "targets"), exist_ok=True)
    rows = []
    for stem in stems:
        split = "testing" if stem.split("_", 1)[0] in test_groups else "training"
        image = image_to_uint8(input_files[stem], args.mean, args.std)
        target = image_to_uint8(target_files[stem], args.mean, args.std)
        image_rel = f"inputs/{stem}.png"
        target_rel = f"targets/{stem}.png"
        if not cv2.imwrite(os.path.join(args.output, image_rel), image):
            raise OSError(f"could not write {image_rel}")
        if not cv2.imwrite(os.path.join(args.output, target_rel), target):
            raise OSError(f"could not write {target_rel}")
        rows.append((split, image_rel, target_rel))

    with open(manifest, "w", newline="") as fh:
        writer = csv.writer(fh, delimiter=";")
        writer.writerow(("set", "input", "target"))
        writer.writerows(rows)

    print(f"Prepared {len(rows)} paired images ({args.input_set} -> "
          f"{args.target_set}) under {args.output}")
    print(f"Specimen groups: {len(groups)}; train groups: "
          f"{len(groups) - n_test}; test groups: {n_test}; seed: {args.seed}")


if __name__ == "__main__":
    main()
