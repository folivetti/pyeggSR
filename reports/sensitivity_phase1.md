# Phase 1 - Sensitivity analysis of expression constants

- method: SALib sobol (SALib 1.5.1), N = 1024, seed = 42, calc_second_order = True
- thresholds: high ST > 0.05, low ST < 0.01; in-between counts as high (conservative); strong pair: S2 > 0.05
- dataset: `dent_Dent` (14 train / 9 test images), loss = 1 - mean IoU on the train split
- bounds: baseline +/-50%, clipped to [0, 255]; log-uniform density ('logunif') for size-like constants, uniform for the rest; baselines < 2 use an absolute interval of +/-32
- samples are rounded to integers before evaluation (constants are integer parameter slots in the existing code)
- NaN/inf/failed samples are replaced by 10 x the 99th percentile of the finite losses and counted in `failed_fraction`
- search range: widest contiguous integer interval around the baseline where the single-constant sweep keeps the loss within 20% of L0 (loss <= 1.2 * L0), inside the sampled bounds

## Expressions analysed

1. `(RobertCross(X2)) - (ThresholdAt1(MorphBlackHat(Kirsch(X2))))` (run `run_9.csv`, final train score 0.9382)
2. `MedianBlur(ThresholdOtsu(Denoizing(Sharpen(Erode(X4)))))` (run `run_6.csv`, final train score 0.9347)
3. `Denoizing(GaussianBlur(Min(X4, DistanceTransformAndThresh(Square(X4)))))` (run `run_16.csv`, final train score 0.9339)
4. `BitwiseAnd(Threshold(Embossing(BinaryInRange(exp(BitwiseAndMask(MorphGradient(X0), Close(X3)))))), AbsoluteDifference2(MorphGradient(X0), X4))` (run `run_25.csv`, final train score 0.9319)
5. `RemoveSmallHoles(BinaryInRange(Pyr(Open(Embossing(X5)))))` (run `run_22.csv`, final train score 0.9301)
6. `Pyr(Mean(Open(Square(BitwiseXor(Sharpen(X3), FluoTopHat(X4)))), GaborFilter(BitwiseXor(Sobel(X2), Sobel(X2)))))` (run `run_1.csv`, final train score 0.9263)
7. `Open(FluoTopHat(Mean(X5, Sharpen(DistanceTransform(X0)))))` (run `run_28.csv`, final train score 0.9257)
8. `(X4) - (MedianBlur(MedianBlur(Sharpen(log(X3)))))` (run `run_30.csv`, final train score 0.9257)
9. `DistanceTransform(Erode(FluoTopHat(BitwiseXor(Max(Min(GaborFilter(X1), X2), X0), X2))))` (run `run_8.csv`, final train score 0.9244)
10. `Embossing(BitwiseAndMask(DistanceTransformAndThresh(X3), X1))` (run `run_19.csv`, final train score 0.9239)

## dent_Dent_01

`(RobertCross(X2)) - (ThresholdAt1(MorphBlackHat(Kirsch(X2))))`

- source run: `results/dent_Dent_100k/run_9.csv` (final train score of run: 0.9382)
- baseline loss: train L0 = 0.7884, test L0 = 0.8221 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 22 | [11, 33] logunif | 0.04781 | 0.2988 | 0.06484 | high | [11, 33] |
| p1 | 198 | [99, 255] unif | 0.7116 | 0.9491 | 0.1449 | high | [99, 255] |
| p2 | 167 | [83.5, 250.5] unif | 0 | 0 | 0 | low | null |
| p3 | 112 | [56, 168] unif | 0 | 0 | 0 | low | null |

**decision: full** - sum(ST)=1.248 > 1.5 x sum(S1)=0.759: constants act mainly through interactions, tune jointly.
Strongly interacting pairs: p0-p1 (S2=0.2464).
Test-split robustness: ST = [0.2762, 0.9526, 0, 0] (same classification).

## dent_Dent_02

`MedianBlur(ThresholdOtsu(Denoizing(Sharpen(Erode(X4)))))`

- source run: `results/dent_Dent/run_6.csv` (final train score of run: 0.9347)
- baseline loss: train L0 = 0.4874, test L0 = 0.5203 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 110 | [55, 165] logunif | 0.3056 | 0.3289 | 0.02633 | high | [55, 165] |
| p1 | 219 | [109.5, 255] unif | 0.6732 | 0.7004 | 0.05544 | high | [192, 255] |
| p2 | 22 | [11, 33] unif | 0 | 0 | 0 | low | null |
| p3 | 178 | [89, 255] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 2/4 constants are high.
Strongly interacting pairs: none above S2 > 0.05.
Test-split robustness: ST = [0.2772, 0.7775, 0, 0] (same classification).

## dent_Dent_03

`Denoizing(GaussianBlur(Min(X4, DistanceTransformAndThresh(Square(X4)))))`

- source run: `results/dent_Dent_100k/run_16.csv` (final train score of run: 0.9339)
- baseline loss: train L0 = 0.619, test L0 = 0.6854 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 51 | [25.5, 76.5] logunif | 1 | 0.9998 | 0.0572 | high | [26, 76] |
| p1 | 24 | [12, 36] unif | 0 | 0 | 0 | low | null |
| p2 | 134 | [67, 201] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 1/3 constants are high.
Strongly interacting pairs: none above S2 > 0.05.
Test-split robustness: ST = [0.9999, 0, 0] (same classification).

## dent_Dent_04

`BitwiseAnd(Threshold(Embossing(BinaryInRange(exp(BitwiseAndMask(MorphGradient(X0), Close(X3)))))), AbsoluteDifference2(MorphGradient(X0), X4))`

- source run: `results/dent_Dent_100k/run_25.csv` (final train score of run: 0.9319)
- baseline loss: train L0 = 0.997, test L0 = 0.9933 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 249 | [124.5, 255] logunif | 0.01742 | 0.1828 | 0.02503 | high | [125, 255] |
| p1 | 188 | [94, 255] unif | 0.8269 | 1.012 | 0.07411 | high | [94, 255] |
| p2 | 194 | [97, 255] unif | 0 | 0 | 0 | low | null |
| p3 | 183 | [91.5, 255] unif | 0 | 0 | 0 | low | null |
| p4 | 201 | [100.5, 255] unif | 0 | 0 | 0 | low | null |
| p5 | 131 | [65.5, 196.5] unif | 0 | 0 | 0 | low | null |
| p6 | 32 | [16, 48] unif | 0 | 0 | 0 | low | null |
| p7 | 214 | [107, 255] unif | 0 | 0 | 0 | low | null |
| p8 | 115 | [57.5, 172.5] unif | 0 | 0 | 0 | low | null |
| p9 | 128 | [64, 192] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 2/10 constants are high.
Strongly interacting pairs: p0-p1 (S2=0.1693).
Test-split robustness: ST = [0.1979, 0.9979, 0, 0, 0, 0, 0, 0, 0, 0] (same classification).

## dent_Dent_05

`RemoveSmallHoles(BinaryInRange(Pyr(Open(Embossing(X5)))))`

- source run: `results/dent_Dent_100k/run_22.csv` (final train score of run: 0.9301)
- baseline loss: train L0 = 0.992, test L0 = 0.9941 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 94 | [47, 141] logunif | 0.984 | 0.9961 | 0.066 | high | [47, 141] |
| p1 | 46 | [23, 69] unif | 0.002674 | 0.01414 | 0.002747 | high | [23, 69] |
| p2 | 237 | [118.5, 255] unif | 0 | 0 | 0 | low | null |
| p3 | 200 | [100, 255] unif | 0 | 0 | 0 | low | null |
| p4 | 164 | [82, 246] unif | 0 | 0 | 0 | low | null |
| p5 | 103 | [51.5, 154.5] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 2/6 constants are high.
Strongly interacting pairs: none above S2 > 0.05.
Test-split robustness: ST = [0.9901, 0.02926, 0, 0, 0, 0] (same classification).

## dent_Dent_06

`Pyr(Mean(Open(Square(BitwiseXor(Sharpen(X3), FluoTopHat(X4)))), GaborFilter(BitwiseXor(Sobel(X2), Sobel(X2)))))`

- source run: `results/dent_Dent/run_1.csv` (final train score of run: 0.9263)
- baseline loss: train L0 = 0.7325, test L0 = 0.7083 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 210 | [105, 255] logunif | 0.1066 | 0.1616 | 0.01752 | high | [105, 255] |
| p1 | 139 | [69.5, 208.5] unif | 0.8388 | 0.8863 | 0.06252 | high | [70, 208] |
| p2 | 113 | [56.5, 169.5] unif | 0 | 0 | 0 | low | null |
| p3 | 115 | [57.5, 172.5] unif | 0 | 0 | 0 | low | null |
| p4 | 58 | [29, 87] unif | 0 | 0 | 0 | low | null |
| p5 | 23 | [11.5, 34.5] unif | 0 | 0 | 0 | low | null |
| p6 | 141 | [70.5, 211.5] unif | 0 | 0 | 0 | low | null |
| p7 | 227 | [113.5, 255] unif | 0 | 0 | 0 | low | null |
| p8 | 16 | [8, 24] unif | 0 | 0 | 0 | low | null |
| p9 | 219 | [109.5, 255] unif | 0 | 0 | 0 | low | null |
| p10 | 211 | [105.5, 255] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 2/11 constants are high.
Strongly interacting pairs: p0-p1 (S2=0.06019).
Test-split robustness: ST = [0.1002, 0.9164, 0, 0, 0, 0, 0, 0, 0, 0, 0] (same classification).

## dent_Dent_07

`Open(FluoTopHat(Mean(X5, Sharpen(DistanceTransform(X0)))))`

- source run: `results/dent_Dent_100k/run_28.csv` (final train score of run: 0.9257)
- baseline loss: train L0 = 0.8198, test L0 = 0.8347 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 70 | [35, 105] logunif | 0.2563 | 0.9143 | 0.1098 | high | [35, 105] |
| p1 | 161 | [80.5, 241.5] unif | 0.06917 | 0.7308 | 0.08719 | high | [81, 241] |
| p2 | 42 | [21, 63] unif | 0 | 0 | 0 | low | null |
| p3 | 194 | [97, 255] unif | 0 | 0 | 0 | low | null |

**decision: full** - sum(ST)=1.645 > 1.5 x sum(S1)=0.326: constants act mainly through interactions, tune jointly.
Strongly interacting pairs: p0-p1 (S2=0.66).
Test-split robustness: ST = [0.7733, 0.5679, 0, 0] (same classification).

## dent_Dent_08

`(X4) - (MedianBlur(MedianBlur(Sharpen(log(X3)))))`

- source run: `results/dent_Dent_100k/run_30.csv` (final train score of run: 0.9257)
- baseline loss: train L0 = 0.7636, test L0 = 0.797 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 179 | [89.5, 255] logunif | 0.9997 | 1 | 0.06488 | high | [90, 255] |
| p1 | 90 | [45, 135] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 1/2 constants are high.
Strongly interacting pairs: none above S2 > 0.05.
Test-split robustness: ST = [1.001, 0] (same classification).

## dent_Dent_09

`DistanceTransform(Erode(FluoTopHat(BitwiseXor(Max(Min(GaborFilter(X1), X2), X0), X2))))`

- source run: `results/dent_Dent_100k/run_8.csv` (final train score of run: 0.9244)
- baseline loss: train L0 = 0.8104, test L0 = 0.8421 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 17 | [8.5, 25.5] logunif | 0.6168 | 0.7656 | 0.08771 | high | [9, 25] |
| p1 | 248 | [124, 255] unif | 0.2742 | 0.3881 | 0.06841 | high | [124, 255] |
| p2 | 114 | [57, 171] unif | 0 | 0 | 0 | low | null |
| p3 | 228 | [114, 255] unif | 0 | 0 | 0 | low | null |
| p4 | 173 | [86.5, 255] unif | 0 | 0 | 0 | low | null |
| p5 | 199 | [99.5, 255] unif | 0 | 0 | 0 | low | null |

**decision: tune_high_only** - only 2/6 constants are high.
Strongly interacting pairs: p0-p1 (S2=0.1032).
Test-split robustness: ST = [0.5861, 0.4733, 0, 0, 0, 0] (same classification).

## dent_Dent_10

`Embossing(BitwiseAndMask(DistanceTransformAndThresh(X3), X1))`

- source run: `results/dent_Dent_100k/run_19.csv` (final train score of run: 0.9239)
- baseline loss: train L0 = 0.9467, test L0 = 0.9669 (loss = 1 - mean IoU; test = held-out split)
- output transform for the indices: none, failed samples: 0.000%

| constant | baseline | bounds used | S1 | ST | ST_conf | class | search range |
|---|---|---|---|---|---|---|---|
| p0 | 194 | [97, 255] unif | 1 | 1 | 0.05931 | high | [97, 255] |

**decision: full** - 1/1 constants are high.
Strongly interacting pairs: none above S2 > 0.05.
Test-split robustness: ST = [1] (same classification).

## Closing note: optimizer and search bounds

The mask should directly shape Phase 2: expressions marked `skip` need no constant tuning at all (their baseline vectors stay fixed), `tune_high_only` runs should optimize only the `mask_high` constants while the rest are frozen at baseline, and `full` runs should tune all flagged constants jointly because the Sobol interaction content is high. The recommended `range` intervals are the natural per-constant search bounds: they are narrower than the full 0-255 domain wherever the loss is flat or degraded, so an optimizer with box constraints (CMA-ES with bounds, DE, TPE) can use them directly and needs far fewer evaluations than a blind 0-255 search. Constants acting mainly through interactions (ST >> S1, or the S2 pairs listed above) should never be tuned one-at-a-time; coordinate-wise or one-dimensional methods would miss that. Finally, the constant slots that are structurally never read by the evaluation (usage lists empty in the mask, ST exactly 0) can be ignored by any tuner - they cannot affect the loss.

## Assumptions (recorded per prompt_opt.md)

1. Baselines are drawn as seeded uniform integers in [0, 255] and recorded in the mask; the run logs never stored constant vectors.
2. 'Within 20% of L0' is read as 'not more than 20% worse': loss <= 1.2 x L0, so improvements are kept in the range.
3. 'Baseline loss acceptable' for `skip` means L0 <= 0.10 (mean IoU >= 0.90) on the train split.
4. 'Most constants high' means > 50% of the constants; 'sum(ST) much larger than sum(S1)' means ratio > 1.5.
5. The `dent_Dent` task has no validation split; the test split is reported separately as the held-out view (baseline losses and per-constant ST on the test samples).
6. The constant-consumption quirk of `evaluate_egraph` (front slicing, shifted only by ContourArea) is preserved exactly: slots read by several nodes at once are one variable for the analysis, and slots no node reads show ST = 0.
