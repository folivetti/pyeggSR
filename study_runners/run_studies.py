#!/usr/bin/env python3
"""Paired, multi-seed studies: pyeggSR vs scussatb/pyCGP.

Automatically discovers segmentation datasets with dataset.csv under
``datasets/``. Optionally includes the prepared W2S reconstruction dataset.
Each run gets the same seed, data loader, resize, output metric, and budget in
output-root fitness-evaluation units. Runs are sequential to avoid CPU/memory
oversubscription; each run's stdout/stderr is saved separately.

Examples:
    python study_runners/run_studies.py --seeds 0-9 --budget 5000
    python study_runners/run_studies.py --datasets dent_Dent,melanoma \
        --seeds 0,1,2 --budget 5000 --methods pyegg,pycgp
    python study_runners/run_studies.py --include-w2s --datasets dent_Dent \
        --seeds 0-4 --budget 5000

W2S is a microscopy denoising/SR benchmark dataset, not a peer CGP algorithm.
This harness compares pyeggSR and pyCGP on W2S paired-image data using shared
reconstruction metrics. The W2S repository's pretrained networks are not run
by this script.
"""

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def parse_ints(value):
    """Parse comma list or inclusive ranges, e.g. '0-4,8'."""
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return list(dict.fromkeys(out))


def discover_datasets():
    import pandas as pd

    found = []
    base = os.path.join(ROOT, "datasets")
    for name in sorted(os.listdir(base)):
        manifest = os.path.join(base, name, "dataset.csv")
        if not os.path.isfile(manifest):
            continue
        columns = [c.lower() for c in pd.read_csv(
            manifest, sep=";", nrows=0
        ).columns]
        if any(c.startswith("label") for c in columns):
            found.append(name)
    return found


def summarize(results):
    from collections import defaultdict
    import numpy as np

    buckets = defaultdict(list)
    for row in results:
        if row.get("status") == "ok":
            buckets[(row["dataset"], row["task"], row["method"])].append(row)

    lines = [
        "# Study report",
        "",
        "Paired seeds; same data splits, resize, output-root evaluation budget, "
        "and rank-weighted objective for pyeggSR and pyCGP.",
        "",
        "W2S is a denoising/SR dataset, not an algorithm. Its official "
        "pretrained methods are not run here; W2S rows compare only the two "
        "CGP implementations on W2S paired data.",
        "",
        "| dataset | task | method | runs | mean test fitness | "
        "median test fitness | mean wall (s) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for (dataset, task, method), rows in sorted(buckets.items()):
        scores = [float(r["test_fitness"]) for r in rows]
        walls = [float(r["wall_s"]) for r in rows]
        lines.append(
            f"| {dataset} | {task} | {method} | {len(rows)} | "
            f"{np.mean(scores):.5f} | {np.median(scores):.5f} | "
            f"{np.mean(walls):.1f} |"
        )

    lines += ["", "## Paired pyeggSR vs pyCGP", ""]
    lines += [
        "| dataset | task | paired seeds | pyegg wins | ties | pyCGP wins "
        "| mean paired difference | Wilcoxon p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    keys = sorted({(r["dataset"], r["task"]) for r in results})
    for dataset, task in keys:
        rows = [r for r in results if r.get("status") == "ok"
                and r["dataset"] == dataset and r["task"] == task]
        by_method_seed = {
            (r["method"], int(r["seed"])): float(r["test_fitness"])
            for r in rows
        }
        seeds = sorted({
            seed for method, seed in by_method_seed if method == "pyegg"
        } & {
            seed for method, seed in by_method_seed if method == "pycgp"
        })
        if not seeds:
            continue
        diffs = np.array([
            by_method_seed[("pyegg", seed)] - by_method_seed[("pycgp", seed)]
            for seed in seeds
        ])
        try:
            from scipy.stats import wilcoxon
            p = float(wilcoxon(diffs).pvalue) if np.any(diffs) else 1.0
        except (ImportError, ValueError):
            p = float("nan")
        lines.append(
            f"| {dataset} | {task} | {len(seeds)} | "
            f"{int(np.sum(diffs > 1e-12))} | {int(np.sum(np.abs(diffs) <= 1e-12))} "
            f"| {int(np.sum(diffs < -1e-12))} | {np.mean(diffs):.5f} | "
            f"{p:.4g} |"
        )
    lines += [
        "",
        "Fitness is the shared descending-rank weighted mean across every "
        "(image, output) score. For segmentation this is IoU; for W2S it is "
        "1 − normalized MSE (larger is better).",
        "",
        "## W2S reconstruction metrics",
        "",
        "| method | runs | mean PSNR (dB) | mean SSIM |",
        "|---|---:|---:|---:|",
    ]
    for method in ("pyegg", "pycgp"):
        rows = [
            r for r in results
            if r.get("status") == "ok" and r.get("task") == "reconstruction"
            and r.get("method") == method and "psnr" in r and "ssim" in r
        ]
        if rows:
            lines.append(
                f"| {method} | {len(rows)} | "
                f"{np.mean([float(r['psnr']) for r in rows]):.4f} | "
                f"{np.mean([float(r['ssim']) for r in rows]):.5f} |"
            )
    lines += [
        "",
        "pyeggSR's evaluation count is output-root fitness evaluations. "
        "pyCGP evaluates every output in each individual; its requested "
        "program count is converted to the same output-root units and may "
        "fall slightly below the budget due to whole-offspring batches.",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="auto",
                    help="auto or comma-separated names under datasets/")
    ap.add_argument("--include-w2s", action="store_true",
                    help="include datasets/w2s reconstruction pairs")
    ap.add_argument("--methods", default="pyegg,pycgp",
                    help="comma-separated: pyegg,pycgp")
    ap.add_argument("--seeds", type=parse_ints, default=parse_ints("0-9"))
    ap.add_argument("--budget", type=int, default=5000,
                    help="output-root fitness evaluations per run")
    ap.add_argument("--nodes", type=int, default=100)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--w2s-images", type=int, default=24,
                    help="W2S max images per split; 0 uses all")
    ap.add_argument("--rules", choices=("none", "exact", "exact+approx"),
                    default="exact")
    ap.add_argument("--out", default=os.path.join("reports", "studies"))
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    if args.budget < 1:
        ap.error("--budget must be positive")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or any(m not in ("pyegg", "pycgp") for m in methods):
        ap.error("--methods must be a comma-separated subset of pyegg,pycgp")
    datasets = discover_datasets() if args.datasets == "auto" else [
        x.strip() for x in args.datasets.split(",") if x.strip()
    ]
    tasks = [(d, "segmentation") for d in datasets]
    if args.include_w2s:
        manifest = os.path.join(ROOT, "datasets", "w2s", "dataset.csv")
        if not os.path.isfile(manifest):
            ap.error(
                "W2S not prepared. Run `python study_runners/prepare_w2s.py` "
                "after checking out the W2S normalized data."
            )
        tasks.append(("w2s", "reconstruction"))

    study_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") \
        + "_" + uuid.uuid4().hex[:6]
    out_dir = os.path.join(args.out, study_id)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=False)
    metadata = vars(args).copy()
    metadata["seeds"] = args.seeds
    metadata.update({
        "study_id": study_id,
        "datasets": datasets + (["w2s"] if args.include_w2s else []),
        "tasks": tasks,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(metadata, fh, indent=2)

    results = []
    for dataset, task in tasks:
        for method in methods:
            for seed in args.seeds:
                runner = os.path.join(
                    ROOT, "study_runners",
                    "run_pyegg.py" if method == "pyegg" else "run_pycgp.py",
                )
                cmd = [
                    sys.executable, runner,
                    "--dataset", dataset,
                    "--task", task,
                    "--seed", str(seed),
                    "--budget", str(args.budget),
                    "--nodes", str(args.nodes),
                    "--scale", str(1.0 if task == "reconstruction" else args.scale),
                    "--study-id", study_id,
                    "--w2s-images", str(args.w2s_images),
                ]
                if method == "pyegg":
                    cmd += ["--rules", args.rules]
                log_path = os.path.join(
                    out_dir, "logs", f"{dataset}__{task}__{method}__{seed}.log"
                )
                started = time.time()
                proc = subprocess.run(
                    cmd, cwd=ROOT, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                wall = time.time() - started
                with open(log_path, "w") as fh:
                    fh.write(proc.stdout)
                result_line = next(
                    (line[len(common.RESULT_PREFIX):]
                     for line in proc.stdout.splitlines()
                     if line.startswith(common.RESULT_PREFIX)),
                    None,
                )
                if proc.returncode == 0 and result_line:
                    row = json.loads(result_line)
                    row.update({
                        "status": "ok",
                        "study_id": study_id,
                        "log": os.path.relpath(log_path, ROOT),
                        "elapsed_s": round(wall, 2),
                    })
                else:
                    row = {
                        "status": "failed",
                        "study_id": study_id,
                        "dataset": dataset,
                        "task": task,
                        "method": method,
                        "seed": seed,
                        "returncode": proc.returncode,
                        "log": os.path.relpath(log_path, ROOT),
                        "elapsed_s": round(wall, 2),
                        "error": proc.stdout[-2000:],
                    }
                results.append(row)
                with open(os.path.join(out_dir, "results.jsonl"), "a") as fh:
                    fh.write(json.dumps(row, allow_nan=True) + "\n")
                print(f"[{row['status']}] {dataset}/{method}/seed={seed} "
                      f"test={row.get('test_fitness', 'n/a')} "
                      f"({wall:.1f}s)", flush=True)
                if row["status"] == "failed" and args.stop_on_error:
                    break
            if results and results[-1]["status"] == "failed" and args.stop_on_error:
                break
        if results and results[-1]["status"] == "failed" and args.stop_on_error:
            break

    report = summarize(results)
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write(report)
    if results:
        fields = sorted({key for row in results for key in row})
        with open(os.path.join(out_dir, "results.csv"), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
    print(f"Study complete: {os.path.relpath(out_dir, ROOT)}")


if __name__ == "__main__":
    main()
