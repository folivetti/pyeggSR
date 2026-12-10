# Reproducible studies

This harness compares this repository's `ceggp.py` implementation (**pyeggSR**)
with the upstream [scussatb/pyCGP](https://github.com/scussatb/pyCGP) CGP
baseline. It discovers all labelled `datasets/*/dataset.csv` datasets, uses
the same image/mask loader and split for both algorithms, and runs paired
seeds. `reports/studies/<study-id>/` stores configuration, per-run logs,
JSONL/CSV results, and a summary report.

## Important distinction about W2S

[IVRL/W2S](https://github.com/IVRL/w2s) is a microscopy denoising and
super-resolution **benchmark, dataset, and collection of reference methods**,
not a single algorithm comparable to CGP. This harness uses its normalized
data as a separate image-restoration task and compares pyeggSR vs pyCGP there.
It does **not** run W2S's pretrained neural networks or MATLAB denoisers.
Also, current pyeggSR/pyCGP image operators return the input spatial size;
they do not implement genuine super-resolution. The default W2S pair is
`avg1 -> avg400` denoising (same resolution), not the `avg1 -> sim` SR task.

## Setup

From the repository root:

```bash
bash study_runners/setup_baselines.sh
python -m pip install -r study_runners/requirements.txt
python study_runners/prepare_w2s.py
```

Install the project's normal Python dependencies as well; the short
`requirements.txt` lists only extra baseline/study packages.

W2S source data is the normalized `data/normalized` directory from the pinned
upstream repository (about 7 GB at the pinned revision). Preparation exports
matching `avg1` inputs and `avg400`
targets to ignored/generated `datasets/w2s/`, inverse-normalizing the NPY
z-scores with the widefield mean/std reported by W2S. It uses an 80/20 split
grouped by specimen ID (seed 42). It refuses to overwrite an existing manifest
unless `--force` is supplied.

## Run studies

```bash
# All local segmentation datasets, 10 paired seeds
python study_runners/run_studies.py --seeds 0-9 --budget 5000

# Smaller initial study
python study_runners/run_studies.py \
  --datasets dent_Dent,melanoma --seeds 0-2 --budget 500

# Include the prepared W2S denoising task as well
python study_runners/run_studies.py \
  --datasets dent_Dent,melanoma --include-w2s --seeds 0-4 --budget 2000
```

For tractable default studies, W2S loads at most 24 images per split using a
fixed sample seed. Use `--w2s-images 0` to evaluate every W2S pair.

The shared fitness is the existing descending-rank weighted mean over
`(image, output)` scores: IoU for segmentation, and `1 - MSE / 255²` for W2S
reconstruction. Both implementations use the same local dataset loader,
resize scale, training/testing split, and score implementation for a given
task. pyCGP gets the same random seed; its whole-program generation budget is
converted to output-root evaluation units (the count can be a little under
the requested budget because offspring are evaluated in batches).
W2S results additionally include mean PSNR and SSIM on the test split.

**Compute cost:** full evaluation for every dataset, seed, and both methods is
substantial. Start with a low budget and 2–3 seeds, inspect the logs/report,
then scale up. Runs are intentionally sequential.

## Result interpretation

- Compare test fitness paired by seed; `report.md` includes means, medians,
  paired win/tie/loss counts, and a Wilcoxon signed-rank p-value where
  available.
- The test split is only scored after evolution. Do not select settings by
  repeatedly comparing test results; use separate validation data for tuning.
- These are controlled algorithm comparisons, not a claim that pyCGP and
  pyeggSR use identical operator implementations. pyCGP's operator library
  comes from its own pinned upstream source.
- For W2S, the reported fitness is a reconstruction score, not IoU; its scale
  is not comparable to segmentation-dataset fitness values.
