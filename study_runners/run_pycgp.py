#!/usr/bin/env python3
"""Run one pyCGP study run (scussatb/pyCGP) and emit a STUDY_RESULT line.

pyCGP is the CGP baseline: its MaskEvaluator reads the same dataset.csv
manifests and optimizes the identical rank-weighted mean-IoU fitness as
pyeggSR, so the systems are directly comparable. The evaluation budget is
matched: 1 + n_it * num_offsprings full program evaluations.

Reconstruction (W2S) uses a small Evaluator subclass with the shared
1 - MSE/255^2 score and the same rank weighting.

Usage:
    python study_runners/run_pycgp.py --dataset dent_Dent --seed 0 \
        --budget 5000 --nodes 100 --scale 0.1
"""

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402  (adds the repo root to sys.path)

import numpy as np  # noqa: E402

PYCGP_ROOT = os.path.join(common.REPO_ROOT, "baselines", "pyCGP")
if not os.path.isdir(PYCGP_ROOT):
    raise SystemExit(f"pyCGP not found at {PYCGP_ROOT} - run setup_baselines.sh")
sys.path.insert(0, PYCGP_ROOT)


class DatasetEvaluator:
    """Score pyCGP on exactly the project loader, splits, and rank-weighted
    metric used by pyeggSR.

    Using the shared loader avoids baseline-specific mask interpolation,
    extension handling, and channel conversion changing the benchmark data.
    """

    def __init__(self, images, masks, reconstruction=False):
        self.input_channels = images
        self.target_masks = masks
        self.n_inputs = len(images[0])
        self.n_outputs = len(masks[0])
        self.reconstruction = reconstruction

    def evaluate(self, cgp, it, displayTrace=False):
        scores = []
        for channels, targets in zip(self.input_channels, self.target_masks):
            outputs = cgp.run(list(channels).copy())
            for target, pred in zip(targets, outputs):
                if self.reconstruction:
                    scores.append(common.recon_score(target, pred))
                else:
                    scores.append(common.iou_score(target, pred))
        return common.rank_weighted(scores)

    def is_cacheable(self, it):
        return True

    def clone(self):
        return DatasetEvaluator(
            self.input_channels, self.target_masks, self.reconstruction
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=5000,
                    help="full multi-output program evaluations")
    ap.add_argument("--nodes", type=int, default=100, help="CGP columns (row=1)")
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--offsprings", type=int, default=5)
    ap.add_argument("--mut-nodes", type=float, default=0.15)
    ap.add_argument("--mut-outputs", type=float, default=0.3)
    ap.add_argument("--task", choices=("segmentation", "reconstruction"),
                    default="segmentation")
    ap.add_argument("--method-tag", default="pycgp")
    ap.add_argument("--study-id", default="manual")
    ap.add_argument("--w2s-images", type=int, default=24,
                    help="maximum W2S images per split; 0 uses all")
    args = ap.parse_args()

    from pycgp import CGP, CGPES
    from pycgp.ipfunctions import build_funcLib

    random.seed(args.seed)
    np.random.seed(args.seed)

    root = os.path.join("datasets", args.dataset) + os.sep
    out_dir = os.path.join("reports", "studies", "genomes",
                           f"{args.study_id}_{args.dataset}_{args.method_tag}_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    if args.task == "segmentation":
        import readimage
        import ceggp

        readimage.TRAIN_SCALE = readimage.TEST_SCALE = args.scale
        train_imgs, train_masks, test_imgs, test_masks, _ = ceggp.load_datasets(
            args.dataset
        )
        evaluator = DatasetEvaluator(
            train_imgs, list(map(list, zip(*train_masks)))
        )
        evaluator_test = DatasetEvaluator(
            test_imgs, list(map(list, zip(*test_masks)))
        )
    else:
        train, test = common.load_w2s(
            os.path.join("datasets", args.dataset), max_images=args.w2s_images
        )
        evaluator = DatasetEvaluator(
            [channels for channels, _ in train],
            [[target] for _, target in train],
            reconstruction=True,
        )
        evaluator_test = DatasetEvaluator(
            [channels for channels, _ in test],
            [[target] for _, target in test],
            reconstruction=True,
        )

    library = build_funcLib()
    father = CGP.random(
        num_inputs=evaluator.n_inputs,
        num_outputs=evaluator.n_outputs,
        num_cols=args.nodes,
        num_rows=1,
        library=library,
        recurrency_distance=1.0,
        recursive=False,
        const_min=0,
        const_max=255,
        input_shape=evaluator.input_channels[0][0].shape
        if args.task == "segmentation" else train[0][0][0].shape,
        dtype="uint8",
    )

    # pyeggSR counts one fitness evaluation per output root; pyCGP evaluates
    # all outputs at once. Convert the shared output-root budget accordingly.
    total_output_roots = args.budget
    program_budget = max(1, total_output_roots // evaluator.n_outputs)
    offsprings = min(args.offsprings, max(1, program_budget - 1))
    n_it = max(0, (program_budget - 1) // offsprings)
    n_program_evals = 1 + n_it * offsprings
    n_evals = n_program_evals * evaluator.n_outputs

    es = CGPES(offsprings, args.mut_nodes, args.mut_outputs, father,
               evaluator, out_dir, 1)

    t0 = time.time()
    es.run(n_it)
    wall = time.time() - t0

    train_fitness = float(es.current_fitness)
    test_fitness = float(evaluator_test.evaluate(es.father, 0))

    extra = {}
    if args.task == "segmentation":
        vals = []
        for channels, targets in zip(evaluator_test.input_channels,
                                     evaluator_test.target_masks):
            masks = es.father.run(list(channels).copy())
            for t, p in zip(targets, masks):
                vals.append(common.iou_score(t, p))
        extra["mean_iou"] = round(float(np.mean(vals)), 6)
    else:
        metrics = [
            common.reconstruction_metrics(target, pred)
            for channels, targets in zip(evaluator_test.input_channels,
                                         evaluator_test.target_masks)
            for target, pred in zip(
                targets, es.father.run(list(channels).copy())
            )
        ]
        for key in metrics[0]:
            extra[key] = float(np.mean([m[key] for m in metrics]))

    print(es.father.to_function_string(
        [f"ch_{i}" for i in range(evaluator.n_inputs)],
        [f"mask_{i}" for i in range(evaluator.n_outputs)]))

    common.emit_result(
        method=args.method_tag,
        dataset=args.dataset,
        task=args.task,
        seed=args.seed,
        train_fitness=train_fitness,
        test_fitness=test_fitness,
        n_evals=n_evals,
        requested_budget=args.budget,
        budget_unit="output-root fitness evaluations",
        output_count=evaluator.n_outputs,
        program_evaluations=n_program_evals,
        nodes=args.nodes,
        scale=args.scale,
        rules="-",
        wall_s=round(wall, 2),
        **extra,
    )


if __name__ == "__main__":
    main()
