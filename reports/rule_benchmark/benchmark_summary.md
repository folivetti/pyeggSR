# Rule benchmark

Fixed-generation comparison of reproducible CGP-grammar genomes. A fixed parameter vector per seed is shared across candidates so cache reuse only occurs for identical evaluated parameter contexts.

## Summary (equal candidate budget)

| Mode | Final best mean ± std | Median | Fitness evals | Avoided | Saturation sec | Verification sec | Mean e-nodes before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.0344 ± 0.0061 | 0.0321 | 238 | 2 | 0.000 | 0.000 | 20.9 → 20.9 |
| exact | 0.0344 ± 0.0061 | 0.0321 | 238 | 2 | 0.016 | 0.269 | 20.9 → 21.2 |
| exact+approx | 0.0344 ± 0.0061 | 0.0321 | 238 | 2 | 0.014 | 0.280 | 20.9 → 21.2 |

## Paired quality test

- none vs exact: all paired scores tied (p=1, effect=0)
- none vs exact+approx: all paired scores tied (p=1, effect=0)
- equal wall time, none vs exact: Wilcoxon p=0.03125, paired rank-biserial effect=-1.000
- equal wall time, none vs exact+approx: Wilcoxon p=0.015625, paired rank-biserial effect=-1.000

## Equal wall-clock budget

| Mode | Mean candidates per seed | Mean best IoU |
|---|---:|---:|
| none | 65.8 | 0.0428 |
| exact | 26.2 | 0.0392 |
| exact+approx | 24.8 | 0.0376 |

The same per-seed wall-time budget was used for every mode; raw curves and per-seed observations are in `benchmark_wallclock.csv`.

## Wall-clock comparison

See `fitness_vs_time.png` for the convergence plot.

## Limitations

- This compares fixed random CGP-grammar candidate batches, not the project's mutation/acceptance loop. It is an isolated rewrite/cache benchmark because `ceggp.py` currently does not use `db.py` saturation.
- `APPROX_RULES` is empty; `exact+approx` therefore currently matches `exact`.
- Dataset and seeds are recorded in the CSV outputs. This run does not establish that saturation improves segmentation quality.
