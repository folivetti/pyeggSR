#!/usr/bin/env python3
"""Run one pyeggSR study run (ceggp.py's evolution) and emit a STUDY_RESULT line.

Tasks:
  segmentation   - ceggp.test_evo on datasets/<name> (IoU fitness)
  reconstruction - same evolution with the W2S loader and a 1 - MSE/255^2
                   fitness (monkey-patched into ceggp; no core changes)

Budget: --budget counts full multi-output program evaluations; ceggp's own
counter increments once per output root, so it is given budget * n_outputs.

Usage:
    python study_runners/run_pyegg.py --dataset dent_Dent --seed 0 \
        --budget 5000 --nodes 100 --scale 0.1 --rules exact
    python study_runners/run_pyegg.py --dataset w2s --task reconstruction \
        --seed 0 --budget 5000
"""

import argparse
import contextlib
import io
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402  (adds the repo root to sys.path)

import numpy as np  # noqa: E402

RE_TRAIN = re.compile(r"Final training score: ([\d.eE+-]+)")
RE_TEST = re.compile(r"Final test score: ([\d.eE+-]+) with (\d+) evaluations")


def n_outputs_of(dataset, task):
    if task == "reconstruction":
        return 1
    import pandas as pd

    manifest = os.path.join("datasets", dataset, "dataset.csv")
    cols = [c.lower() for c in pd.read_csv(manifest, sep=";", nrows=0).columns]
    return max(1, sum(c.startswith("label") for c in cols))


def prepare_reconstruction(dataset, w2s_images):
    """Monkey-patch ceggp so the W2S pairs flow through the normal loop."""
    import ceggp

    def load_w2s_dataset(_name):
        train, test = common.load_w2s(
            os.path.join("datasets", dataset), max_images=w2s_images
        )
        imgs = [ch for ch, _ in train]
        masks = [[t for _, t in train]]
        test_imgs = [ch for ch, _ in test]
        test_masks = [[t for _, t in test]]
        return imgs, masks, test_imgs, test_masks, 1

    def recon_iou(y_true, y_pred):
        return common.recon_score(y_true, y_pred)

    ceggp.load_datasets = load_w2s_dataset
    ceggp.compute_iou = recon_iou
    ceggp.DIM = 1


def capture_reconstruction_metrics(ceggp):
    """Wrap the test-score call to report standard PSNR/SSIM for its champion."""
    import numpy as np

    original = ceggp.calc_test_score

    def measured(egraph, imgs, masks):
        label = 0
        scores = ceggp.cache_fitness[label]
        root = max(scores, key=lambda k: sum(scores[k]))
        params = ceggp.cache_params[label][root]
        expr = ceggp.canonicalize_root(egraph, root)
        eval_graph, eval_root = ceggp.compiled_expr(expr)
        pairs = []
        for channels, target in zip(imgs, masks[label]):
            data = {i: ch for i, ch in enumerate(channels)}
            pred, _ = ceggp.evaluate_egraph(
                eval_root, eval_graph, params, data, False
            )
            pairs.append((target, np.asarray(pred).copy()))
        metrics = [
            common.reconstruction_metrics(target, pred)
            for target, pred in pairs
        ]
        ceggp.STUDY_RECON_METRICS = {
            key: float(np.mean([m[key] for m in metrics]))
            for key in metrics[0]
        }
        return original(egraph, imgs, masks)

    ceggp.calc_test_score = measured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=5000,
                    help="full multi-output program evaluations")
    ap.add_argument("--nodes", type=int, default=100)
    ap.add_argument("--p-node", type=float, default=0.3)
    ap.add_argument("--p-edge", type=float, default=0.6)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--rules", choices=("none", "exact", "exact+approx"),
                    default="exact")
    ap.add_argument("--task", choices=("segmentation", "reconstruction"),
                    default="segmentation")
    ap.add_argument("--method-tag", default="pyegg")
    ap.add_argument("--study-id", default="manual")
    ap.add_argument("--w2s-images", type=int, default=24,
                    help="maximum W2S images per split; 0 uses all")
    args = ap.parse_args()

    import readimage
    readimage.TRAIN_SCALE = readimage.TEST_SCALE = args.scale

    import ceggp
    import rules_image

    ceggp.RULE_MODE = args.rules
    ceggp.ACTIVE_RULES = (
        ()
        if args.rules == "none"
        else rules_image.EXACT_RULES
        if args.rules == "exact"
        else rules_image.EXACT_RULES + rules_image.APPROX_RULES
    )
    if args.task == "reconstruction":
        prepare_reconstruction(args.dataset, args.w2s_images)
        capture_reconstruction_metrics(ceggp)

    n_out = n_outputs_of(args.dataset, args.task)
    # ceggp's counter is per output-root objective evaluation. The matched
    # study budget is in those units (the pyCGP runner accounts for all
    # outputs produced by each whole-program evaluation).
    n_evals = args.budget
    max_iter = max(40000, n_evals)

    random.seed(args.seed)
    np.random.seed(args.seed)

    log = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(log):
        ceggp.test_evo(args.nodes, args.p_node, args.p_edge,
                       n_evals, max_iter, args.dataset)
    wall = time.time() - t0

    text = log.getvalue()
    sys.stderr.write(text)  # keep the run log out of the result channel

    mt, mv = RE_TRAIN.search(text), RE_TEST.search(text)
    if not (mt and mv):
        raise SystemExit("could not parse ceggp score lines from the run log")

    result = dict(
        method=args.method_tag,
        study_id=args.study_id,
        dataset=args.dataset,
        task=args.task,
        seed=args.seed,
        train_fitness=float(mt.group(1)),
        test_fitness=float(mv.group(1)),
        n_evals=int(mv.group(2)),
        requested_budget=args.budget,
        budget_unit="output-root fitness evaluations",
        output_count=n_out,
        nodes=args.nodes,
        scale=args.scale,
        rules=args.rules,
        wall_s=round(time.time() - t0, 2),
    )
    if args.task == "reconstruction":
        result.update(ceggp.STUDY_RECON_METRICS)
    common.emit_result(**result)


if __name__ == "__main__":
    main()
