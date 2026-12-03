# Observational equivalence search

Seed: `20261203`. Domains: grayscale uint8 and binary uint8, kept separate.
Environment: Python `3.11.13`, NumPy `2.2.5`, OpenCV `4.12.0`, SciPy `1.15.2`, scikit-image `0.26.0`.
Signatures hash outputs from the evaluator's `f_*` functions across all listed inputs and parameter contexts.
Operator parameters are external; the script mirrors `evaluate_egraph`'s current prefix/slicing behavior.

## Test suite

- 6 binary inputs
- 7 synthetic grayscale inputs
- 7 real-image grayscale inputs
- 16 parameter contexts for unary programs
- Binary operands are also challenged with an independent binary image; grayscale operands with an independent grayscale image, in addition to same/zero/255 cases.
- Parameter codes cover effective odd kernels 3/5/7/9 plus larger sizes, morphology shapes, and threshold values/modes.
- Real inputs: one deterministic training image per manifest, converted to grayscale and resized to at most 32×32.

## Enumeration counts

| Operator nodes | Candidates attempted | Unique signatures expanded | Errors | Truncated |
|---:|---:|---:|---:|---:|
| 1 | 68 | 52 | 0 | no |
| 2 | 1976 | 1713 | 0 | no |
| 3 | 3000 | 2561 | 0 | yes |
| 4 | 3000 | 2559 | 0 | yes |

Observed pair counts: exact-all=1159, exact-binary=977, exact-interior=39, approx=0.
Recorded node reductions: 0=669, 1=1212, 2=198, 3=96.

## Equivalences

Candidates are ranked by node reduction, then sampled CGP root-operator frequency. This frequency is a structural estimate, not a measured runtime hit rate.

| LHS | RHS | Class | Conditions | Tests | Max diff | Reduction | Counterexample |
|---|---|---|---|---:|---:|---:|---|
| `Canny(GaborFilter(BinaryInRange(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Canny(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Canny(Log(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Canny(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Open(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 3 | real:dent:0:same (param-context 0) |
| `Open(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Open(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Open(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Open(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Open(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Open(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransform(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Close(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransform(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransform(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransform(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `InRange(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(Close(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(Open(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `InRange(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Kirsch(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Laplacian(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphBlackHat(Close(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphBlackHat(Close(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphBlackHat(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphBlackHat(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphBlackHat(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphBlackHat(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `MorphGradient(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `RobertCross(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Threshold(GaborFilter(BinaryInRange(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Close(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransformAndThresh(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransformAndThresh(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `DistanceTransformAndThresh(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Erode(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 3 | real:dent:0:same (param-context 0) |
| `Erode(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `Erode(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Erode(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Erode(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Erode(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Erode(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Square(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `Square(Log(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphTopHat(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphTopHat(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphTopHat(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphTopHat(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphTopHat(Open(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `MorphTopHat(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `GaborFilter(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `GaborFilter(Log(BinaryInRange(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 211 | 3 | gray-noise-7:same (param-context 0) |
| `GaborFilter(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `FillHoles(Close(BitwiseNot(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `FillHoles(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 3 | binary-noise-7:same (param-context 0) |
| `FillHoles(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `FillHoles(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `RemoveSmallHoles(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-16:same (param-context 0) |
| `RemoveSmallHoles(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 3 | gray-noise-16:same (param-context 0) |
| `RemoveSmallHoles(Close(BitwiseNot(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `RemoveSmallHoles(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `RemoveSmallHoles(Exp(AbsoluteDifference(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 3 | binary-noise-16:same (param-context 0) |
| `RemoveSmallHoles(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 3 | — |
| `RemoveSmallHoles(Exp(BitwiseNot(AbsoluteDifference(X0))))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-16:same (param-context 0) |
| `Sobel(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 3 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Add(X0, X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 2 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Sharpen(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 229 | 2 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Square(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 229 | 2 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(SquareRoot(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 2 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Threshold(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 2 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Exp(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 232 | 2 | gray-noise-7:same (param-context 0) |
| `Canny(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Canny(Log(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Canny(Log(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(Canny(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(GaborFilter(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(GaborFilter(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(MorphBlackHat(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(MorphBlackHat(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(MorphTopHat(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Open(MorphTopHat(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `AbsoluteDifference(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(BitwiseNot(AbsoluteDifference(X0)))` | `AbsoluteDifference(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(BitwiseNot(BinaryInRange(X0)))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(BitwiseNot(X0))` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(Close(BitwiseNot(AbsoluteDifference(X0))))` | `Open(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(Close(BitwiseNot(X0)))` | `Open(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `Denoizing(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 2 | real:dent:0:same (param-context 0) |
| `BitwiseNot(Denoizing(BitwiseNot(X0)))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 2 | real:dent:0:same (param-context 0) |
| `BitwiseNot(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `Erode(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(Dilate(BitwiseNot(X0)))` | `Erode(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `Dilate(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(Erode(BitwiseNot(X0)))` | `Dilate(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `BitwiseNot(GaborFilter(BinaryInRange(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 3) |
| `ContourArea(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-thin-line-16:same (param-context 0) |
| `ContourArea(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Close(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Dilate(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Exp(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `DistanceTransform(Exp(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(GaussianBlur(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Pyr(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Pyr(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(BinaryInRange(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(BinaryInRange(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(BinaryInRange(BitwiseNot(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(BitwiseNot(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Canny(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Canny(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Close(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Close(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(ContourArea(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(ContourArea(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(ContourArea(BitwiseNot(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Dilate(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Dilate(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(DistanceTransformAndThresh(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(DistanceTransformAndThresh(BitwiseNot(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Erode(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Erode(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(Exp(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(FillHoles(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(FillHoles(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(MedianBlur(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(MorphBlackHat(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(MorphGradient(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(MorphTopHat(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(Open(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(RelativeDifference(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `InRange(RemoveSmallHoles(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(RemoveSmallHoles(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(RemoveSmallObjects(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(RemoveSmallObjects(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `InRange(RobertCross(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `Kirsch(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Embossing(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Exp(GaborFilter(BinaryInRange(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 3) |
| `FluoTopHat(Exp(BitwiseNot(X0)))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Laplacian(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(Close(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphBlackHat(Close(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphBlackHat(Close(BitwiseNot(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphBlackHat(Erode(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphBlackHat(Erode(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphBlackHat(Erode(BitwiseNot(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphBlackHat(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `RobertCross(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Threshold(Add(X0, X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 2 | gray-noise-7:same (param-context 0) |
| `Threshold(Exp(BinaryInRange(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 4) |
| `Threshold(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Threshold(RelativeDifference(BinaryInRange(X0)))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 3) |
| `Threshold(Sharpen(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 2 | gray-noise-7:same (param-context 0) |
| `Threshold(Square(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 2 | gray-noise-7:same (param-context 0) |
| `Threshold(SquareRoot(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 2 | gray-noise-7:same (param-context 0) |
| `Threshold(ThresholdOtsu(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 2 | gray-noise-7:same (param-context 0) |
| `Close(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Close(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Dilate(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Exp(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `DistanceTransformAndThresh(Exp(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(GaussianBlur(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Pyr(AbsoluteDifference(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Pyr(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Erode(Canny(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Erode(GaborFilter(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Erode(GaborFilter(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Erode(MorphBlackHat(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Erode(MorphBlackHat(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Erode(MorphTopHat(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Erode(MorphTopHat(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Log(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `Log(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Log(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `Square(Add(X0, X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 2 | gray-noise-7:same (param-context 0) |
| `Square(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Square(Log(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Square(Log(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Square(Sharpen(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 2 | gray-noise-7:same (param-context 0) |
| `Square(Square(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 122 | 2 | gray-noise-7:same (param-context 0) |
| `Square(SquareRoot(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 2 | 2 | gray-noise-7:same (param-context 0) |
| `Square(Threshold(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 2 | gray-noise-7:same (param-context 0) |
| `Square(ThresholdOtsu(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Add(X0, X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Sharpen(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 177 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Square(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 15 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(SquareRoot(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 120 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Threshold(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 2 | gray-noise-7:same (param-context 0) |
| `SquareRoot(ThresholdOtsu(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 2 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `AbsoluteDifference(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Denoizing(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 247 | 2 | gray-noise-7:same (param-context 0) |
| `Dilate(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Dilate(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphTopHat(Dilate(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphTopHat(Dilate(BitwiseNot(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphTopHat(MorphGradient(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Open(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `MorphTopHat(Open(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `Pyr(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(Close(BitwiseNot(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `RemoveSmallObjects(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `RemoveSmallObjects(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `RemoveSmallObjects(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(AbsoluteDifference(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(BinaryInRange(BinaryInRange(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `GaborFilter(BinaryInRange(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(BitwiseNot(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Canny(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Close(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(ContourArea(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Denoizing(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Dilate(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Dilate(BitwiseNot(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(DistanceTransform(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(DistanceTransformAndThresh(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Embossing(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Erode(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Exp(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(FillHoles(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(GaussianBlur(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Kirsch(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Laplacian(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Log(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(MedianBlur(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(MorphBlackHat(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(MorphGradient(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(MorphTopHat(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Open(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Pyr(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(RelativeDifference(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(RemoveSmallHoles(AbsoluteDifference(X0)))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `GaborFilter(RemoveSmallHoles(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(RemoveSmallObjects(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(RobertCross(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Sobel(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `MedianBlur(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 2 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `FillHoles(Exp(BinaryInRange(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `FillHoles(Exp(BitwiseNot(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | real:melanoma:0:same (param-context 0) |
| `FillHoles(Exp(BitwiseNot(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 2 | real:melanoma:0:same (param-context 0) |
| `FillHoles(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(Add(X0, X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 194 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(Sharpen(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 237 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(Square(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 215 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(SquareRoot(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 194 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(Threshold(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 2 | gray-noise-7:same (param-context 0) |
| `Sharpen(ThresholdOtsu(X0))` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 2 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Exp(AbsoluteDifference(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Exp(AbsoluteDifference(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Exp(BinaryInRange(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 2 | — |
| `RemoveSmallHoles(Exp(BitwiseNot(X0)))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-16:same (param-context 0) |
| `Sobel(GaborFilter(BinaryInRange(X0)))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 2 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(AbsoluteDifference2(X0, X1))` | `AbsoluteDifference2(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:zero (param-context 0) |
| `ThresholdOtsu(Add(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BinaryInRange(AbsoluteDifference(X0)))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BinaryInRange(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BinaryInRange(X0))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BitwiseAnd(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(BitwiseAndMask(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(BitwiseAndMask(X1, X0))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseNot(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BitwiseNot(BinaryInRange(X0)))` | `BitwiseNot(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BitwiseNot(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 125 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(BitwiseOr(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(BitwiseXor(X0, X1))` | `BitwiseXor(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:zero (param-context 0) |
| `ThresholdOtsu(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Close(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ContourArea(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ContourArea(BinaryInRange(X0)))` | `ContourArea(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `ContourArea(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ContourArea(BitwiseNot(X0)))` | `ContourArea(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ContourArea(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Dilate(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(DistanceTransform(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 119 | 1 | gray-gradient-16:same (param-context 0) |
| `ThresholdOtsu(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(DistanceTransformAndThresh(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Erode(BitwiseNot(X0)))` | `Erode(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 102 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `FluoTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FluoTopHat(BinaryInRange(X0)))` | `FluoTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(FluoTopHat(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 140 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 83 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Log(BinaryInRange(AbsoluteDifference(X0))))` | `Log(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Log(BinaryInRange(X0)))` | `Log(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Log(X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 4 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Max(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MedianBlur(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Min(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MorphBlackHat(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MorphGradient(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(RelativeDifference(BinaryInRange(X0)))` | `RelativeDifference(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 81 | 1 | real:dent:0:same (param-context 3) |
| `ThresholdOtsu(RelativeDifference(X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 207 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(Sub(X0, X1))` | `Sub(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:zero (param-context 0) |
| `ThresholdOtsu(Sub(X1, X0))` | `Sub(X1, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 125 | 1 | gray-noise-7:ones (param-context 0) |
| `ThresholdOtsu(ThresholdOtsu(AbsoluteDifference(AbsoluteDifference(X0))))` | `ThresholdOtsu(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ThresholdOtsu(AbsoluteDifference(X0)))` | `ThresholdOtsu(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(ThresholdOtsu(X0))` | `ThresholdOtsu(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdOtsu(X0)` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `BinaryInRange(Add(X0, X0))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Canny(BinaryInRange(X0)))` | `BinaryInRange(Canny(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(GaborFilter(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 9) |
| `BinaryInRange(GaborFilter(BinaryInRange(X0)))` | `BinaryInRange(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(Log(BinaryInRange(X0)))` | `BinaryInRange(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 6) |
| `BinaryInRange(MorphBlackHat(BinaryInRange(X0)))` | `BinaryInRange(MorphTopHat(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(MorphGradient(BinaryInRange(X0)))` | `BinaryInRange(MorphGradient(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(MorphTopHat(BinaryInRange(X0)))` | `BinaryInRange(MorphBlackHat(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(RelativeDifference(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(Sharpen(X0))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Square(X0))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(SquareRoot(X0))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Threshold(X0))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 1) |
| `BinaryInRange(ThresholdOtsu(X0))` | `BinaryInRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Add(X0, X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(BinaryInRange(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `Canny(BinaryInRange(BitwiseNot(X0)))` | `Canny(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(BitwiseNot(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(BitwiseNot(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(BitwiseNot(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Close(BitwiseNot(AbsoluteDifference(X0))))` | `Canny(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Close(BitwiseNot(X0)))` | `Canny(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `Canny(Denoizing(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Denoizing(BitwiseNot(X0)))` | `Canny(Denoizing(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `Canny(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Dilate(BitwiseNot(X0)))` | `Canny(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(DistanceTransformAndThresh(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 1) |
| `Canny(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `Canny(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Erode(BitwiseNot(X0)))` | `Canny(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 6) |
| `Canny(Exp(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 6) |
| `Canny(Exp(BitwiseNot(X0)))` | `Canny(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(FluoTopHat(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(Log(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Canny(Sharpen(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(Square(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(SquareRoot(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(Threshold(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Canny(ThresholdOtsu(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Open(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Add(X0, X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 1 | gray-noise-7:same (param-context 0) |
| `Open(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Canny(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Open(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `Dilate(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Dilate(AbsoluteDifference(X0)))` | `Dilate(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `Dilate(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Dilate(X0))` | `Dilate(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(GaborFilter(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Open(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Open(MorphBlackHat(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Open(MorphGradient(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 128 | 1 | gray-noise-7:same (param-context 0) |
| `Open(MorphTopHat(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | `Open(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Open(AbsoluteDifference(X0)))` | `Open(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(Open(X0))` | `Open(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Open(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `Open(Sharpen(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 177 | 1 | gray-noise-7:same (param-context 0) |
| `Open(ThresholdOtsu(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `BitwiseNot(AbsoluteDifference2(X0, X1))` | `BitwiseXor(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 244 | 1 | gray-noise-7:independent (param-context 0) |
| `BitwiseNot(Add(X0, X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(BitwiseXor(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `BitwiseNot(BitwiseXor(X0, X1))` | `AbsoluteDifference2(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 244 | 1 | gray-noise-7:independent (param-context 0) |
| `BitwiseNot(InRange(X0))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(Square(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(SquareRoot(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(Threshold(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(ThresholdOtsu(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `ContourArea(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(Add(X0, X0))` | `ContourArea(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `ContourArea(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(Canny(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 1) |
| `ContourArea(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(GaussianBlur(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 0) |
| `ContourArea(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ContourArea(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(GaussianBlur(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 0) |
| `ContourArea(Sharpen(X0))` | `ContourArea(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ContourArea(Square(X0))` | `ContourArea(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ContourArea(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(SquareRoot(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(SquareRoot(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ContourArea(Threshold(X0))` | `ContourArea(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `ContourArea(ThresholdOtsu(X0))` | `ContourArea(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Add(X0, X0))` | `DistanceTransform(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 77 | 1 | real:dent:0:same (param-context 0) |
| `DistanceTransform(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Canny(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 77 | 1 | gray-noise-16:same (param-context 0) |
| `DistanceTransform(DistanceTransform(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransform(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(DistanceTransform(AbsoluteDifference(X0)))` | `DistanceTransform(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(DistanceTransform(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransform(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(DistanceTransform(BinaryInRange(X0)))` | `DistanceTransform(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(DistanceTransform(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransform(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(DistanceTransform(BitwiseNot(X0)))` | `DistanceTransform(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(DistanceTransform(X0))` | `DistanceTransform(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Exp(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(FluoTopHat(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Log(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransform(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Log(BinaryInRange(X0)))` | `DistanceTransform(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Log(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransform(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(RelativeDifference(BinaryInRange(X0)))` | `DistanceTransform(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(RelativeDifference(X0))` | `DistanceTransform(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Sharpen(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(Square(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransform(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(SquareRoot(AbsoluteDifference(X0)))` | `DistanceTransform(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(SquareRoot(X0))` | `DistanceTransform(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransform(Threshold(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(ThresholdOtsu(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `GaussianBlur(Add(X0, X0))` | `GaussianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 119 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `GaussianBlur(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 190 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 159 | 1 | gray-thin-line-16:same (param-context 0) |
| `GaussianBlur(Sharpen(X0))` | `GaussianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 65 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(Square(X0))` | `GaussianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(SquareRoot(X0))` | `GaussianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(Threshold(X0))` | `GaussianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 186 | 1 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(ThresholdOtsu(X0))` | `GaussianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 219 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(AbsoluteDifference2(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Add(X0, X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Add(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(BinaryInRange(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(BitwiseAnd(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:zero (param-context 0) |
| `InRange(BitwiseAndMask(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:zero (param-context 0) |
| `InRange(BitwiseAndMask(X1, X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:zero (param-context 0) |
| `InRange(BitwiseNot(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(BitwiseOr(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:ones (param-context 0) |
| `InRange(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(BitwiseXor(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Canny(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(Close(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(ContourArea(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(Dilate(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(DistanceTransformAndThresh(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(Erode(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(FillHoles(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(FluoTopHat(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(GaborFilter(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 9) |
| `InRange(InRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `InRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(InRange(AbsoluteDifference(X0)))` | `InRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(InRange(X0))` | `InRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(Log(BinaryInRange(X0)))` | `Log(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 1 | gray-noise-7:same (param-context 6) |
| `InRange(Max(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:ones (param-context 0) |
| `InRange(MedianBlur(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Min(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:zero (param-context 0) |
| `InRange(MorphBlackHat(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(MorphGradient(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(MorphTopHat(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Open(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(RemoveSmallHoles(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(RemoveSmallObjects(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `InRange(Sharpen(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Square(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(SquareRoot(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Sub(X0, X1))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Sub(X1, X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(Threshold(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `InRange(ThresholdOtsu(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Kirsch(Add(X0, X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Kirsch(FluoTopHat(X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(Sharpen(X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 228 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(Square(X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 110 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(SquareRoot(X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 120 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(Threshold(X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Kirsch(ThresholdOtsu(X0))` | `Kirsch(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 249 | 1 | gray-noise-7:same (param-context 0) |
| `Add(X0, X0)` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Embossing(Add(X0, X0))` | `Embossing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Embossing(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `Embossing(Sharpen(X0))` | `Embossing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(Square(X0))` | `Embossing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 231 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(SquareRoot(X0))` | `Embossing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 241 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(Threshold(X0))` | `Embossing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Embossing(ThresholdOtsu(X0))` | `Embossing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(Add(X0, X0))` | `Exp(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 181 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(BitwiseXor(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Exp(InRange(X0))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(Sharpen(X0))` | `Exp(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(Square(X0))` | `Exp(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(SquareRoot(X0))` | `Exp(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 181 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(Threshold(X0))` | `Exp(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Exp(ThresholdOtsu(X0))` | `Exp(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(Add(X0, X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(DistanceTransform(X0))` | `DistanceTransform(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 85 | 1 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(DistanceTransformAndThresh(BinaryInRange(X0)))` | `FluoTopHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 1) |
| `FluoTopHat(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(FluoTopHat(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(Log(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-16:same (param-context 9) |
| `FluoTopHat(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-16:same (param-context 9) |
| `FluoTopHat(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FluoTopHat(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(RobertCross(BinaryInRange(AbsoluteDifference(X0))))` | `RobertCross(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 151 | 1 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(RobertCross(BinaryInRange(X0)))` | `RobertCross(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 151 | 1 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(RobertCross(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 161 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(Sharpen(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(Square(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 50 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(SquareRoot(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 46 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(Threshold(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(ThresholdOtsu(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 216 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Laplacian(Add(X0, X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Laplacian(FluoTopHat(X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(Sharpen(X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(Square(X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(SquareRoot(X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(Threshold(X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Laplacian(ThresholdOtsu(X0))` | `Laplacian(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(Add(X0, X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 125 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(BinaryInRange(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `MorphBlackHat(BinaryInRange(BitwiseNot(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(BitwiseNot(AbsoluteDifference(X0)))` | `MorphTopHat(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(BitwiseNot(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(BitwiseNot(X0))` | `MorphTopHat(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(Close(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `MorphTopHat(Denoizing(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent:0:same (param-context 0) |
| `MorphBlackHat(Denoizing(BitwiseNot(X0)))` | `MorphTopHat(Denoizing(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent:0:same (param-context 0) |
| `MorphBlackHat(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `MorphTopHat(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(Dilate(BitwiseNot(X0)))` | `MorphTopHat(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(Erode(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphBlackHat(Exp(BitwiseNot(X0)))` | `MorphTopHat(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(FluoTopHat(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 197 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(Sharpen(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(Square(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(SquareRoot(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(Threshold(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 1 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(ThresholdOtsu(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Add(X0, X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 121 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(BinaryInRange(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `MorphGradient(BinaryInRange(BitwiseNot(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `MorphGradient(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(BitwiseNot(AbsoluteDifference(X0)))` | `MorphGradient(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(BitwiseNot(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(BitwiseNot(X0))` | `MorphGradient(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Close(BitwiseNot(AbsoluteDifference(X0))))` | `MorphGradient(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Close(BitwiseNot(X0)))` | `MorphGradient(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `MorphGradient(Denoizing(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent:0:same (param-context 0) |
| `MorphGradient(Denoizing(BitwiseNot(X0)))` | `MorphGradient(Denoizing(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent:0:same (param-context 0) |
| `MorphGradient(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `MorphGradient(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Dilate(BitwiseNot(X0)))` | `MorphGradient(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(DistanceTransformAndThresh(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 1) |
| `MorphGradient(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `MorphGradient(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Erode(BitwiseNot(X0)))` | `MorphGradient(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphGradient(Exp(BitwiseNot(X0)))` | `MorphGradient(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(FluoTopHat(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 236 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(Sharpen(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 222 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(Square(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(SquareRoot(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(Threshold(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 1 | gray-noise-7:same (param-context 0) |
| `MorphGradient(ThresholdOtsu(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RobertCross(Add(X0, X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 231 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(BinaryInRange(BinaryInRange(X0)))` | `RobertCross(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `RobertCross(BinaryInRange(BitwiseNot(X0)))` | `RobertCross(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `RobertCross(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RobertCross(BitwiseNot(BinaryInRange(X0)))` | `RobertCross(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RobertCross(BitwiseNot(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent:0:same (param-context 0) |
| `RobertCross(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RobertCross(Close(BitwiseNot(X0)))` | `RobertCross(Open(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(Dilate(BitwiseNot(X0)))` | `RobertCross(Erode(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(Erode(BitwiseNot(X0)))` | `RobertCross(Dilate(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(Exp(BitwiseNot(X0)))` | `RobertCross(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(FluoTopHat(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 244 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(Sharpen(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 240 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(Square(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(SquareRoot(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 209 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(Threshold(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 1 | gray-noise-7:same (param-context 0) |
| `RobertCross(ThresholdOtsu(X0))` | `RobertCross(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 232 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(AbsoluteDifference2(X0, X1))` | `AbsoluteDifference2(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:zero (param-context 0) |
| `Threshold(Add(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BinaryInRange(AbsoluteDifference(X0)))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BinaryInRange(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BinaryInRange(X0))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BitwiseAnd(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(BitwiseAndMask(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(BitwiseAndMask(X1, X0))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseNot(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BitwiseNot(BinaryInRange(X0)))` | `BitwiseNot(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BitwiseNot(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(BitwiseOr(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(BitwiseXor(X0, X1))` | `BitwiseXor(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:zero (param-context 0) |
| `Threshold(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(Close(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(ContourArea(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(ContourArea(BinaryInRange(X0)))` | `ContourArea(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `ContourArea(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(ContourArea(BitwiseNot(X0)))` | `ContourArea(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(ContourArea(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(Dilate(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(DistanceTransformAndThresh(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Erode(BitwiseNot(X0)))` | `Erode(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(FluoTopHat(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(Max(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MedianBlur(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(Min(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MorphBlackHat(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MorphGradient(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Threshold(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Sub(X0, X1))` | `Sub(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:zero (param-context 0) |
| `Threshold(Sub(X1, X0))` | `Sub(X1, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:ones (param-context 0) |
| `Threshold(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Threshold(AbsoluteDifference(X0)))` | `Threshold(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(Threshold(X0))` | `Threshold(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Threshold(X0)` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseOr(X0, X0)` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Add(X0, X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 1 | gray-noise-7:same (param-context 0) |
| `Close(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(MorphGradient(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Close(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `Close(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(AbsoluteDifference(X0)))` | `Close(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(BitwiseNot(AbsoluteDifference(X0))))` | `Close(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Close(X0))` | `Close(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(ContourArea(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(ContourArea(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Close(ContourArea(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Close(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | `Erode(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Erode(AbsoluteDifference(X0)))` | `Erode(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `Erode(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Erode(BitwiseNot(X0)))` | `Erode(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(Erode(X0))` | `Erode(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Close(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 0) |
| `Close(FillHoles(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 1 | gray-noise-7:same (param-context 0) |
| `Close(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Close(Sharpen(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 150 | 1 | gray-noise-7:same (param-context 0) |
| `Close(ThresholdOtsu(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Add(X0, X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 7) |
| `DistanceTransformAndThresh(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 4) |
| `DistanceTransformAndThresh(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent_Desmodonte:0:same (param-context 7) |
| `DistanceTransformAndThresh(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Canny(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 7) |
| `DistanceTransformAndThresh(DistanceTransform(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransform(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransform(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransform(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransform(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransform(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransform(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 1) |
| `DistanceTransformAndThresh(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 1) |
| `DistanceTransformAndThresh(Exp(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(FluoTopHat(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Log(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Log(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Log(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 1) |
| `DistanceTransformAndThresh(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 4) |
| `DistanceTransformAndThresh(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(RelativeDifference(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(RelativeDifference(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Sharpen(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Square(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(SquareRoot(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(SquareRoot(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `DistanceTransformAndThresh(Threshold(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(ThresholdOtsu(X0))` | `DistanceTransformAndThresh(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Add(X0, X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Canny(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `Close(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Dilate(AbsoluteDifference(X0)))` | `Close(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Dilate(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `Close(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Dilate(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Dilate(X0))` | `Close(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(GaborFilter(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(MorphBlackHat(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(MorphTopHat(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | `Erode(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Open(AbsoluteDifference(X0)))` | `Erode(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Open(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(Open(X0))` | `Erode(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Erode(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `Erode(RemoveSmallObjects(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(Sharpen(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 177 | 1 | gray-noise-7:same (param-context 0) |
| `Erode(ThresholdOtsu(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 1 | gray-noise-7:same (param-context 0) |
| `Log(Add(X0, X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | gray-noise-7:same (param-context 0) |
| `Log(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Log(Exp(BinaryInRange(X0)))` | `Log(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Log(Exp(BitwiseNot(X0)))` | `Log(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 1 | gray-noise-7:same (param-context 0) |
| `Log(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 187 | 1 | gray-noise-7:same (param-context 0) |
| `Log(Sharpen(X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 1 | gray-noise-7:same (param-context 0) |
| `Log(Square(X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 3 | 1 | gray-noise-7:same (param-context 0) |
| `Log(SquareRoot(X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 2 | 1 | gray-noise-7:same (param-context 0) |
| `Log(Threshold(X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 1 | gray-noise-7:same (param-context 0) |
| `Log(ThresholdOtsu(X0))` | `Log(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 1 | gray-noise-7:same (param-context 0) |
| `Max(X0, X0)` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Mean(X0, X0)` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Min(X0, X0)` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(AbsoluteDifference2(X0, X1))` | `AbsoluteDifference2(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:zero (param-context 0) |
| `Square(Add(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BinaryInRange(AbsoluteDifference(X0)))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BinaryInRange(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BinaryInRange(X0))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BitwiseAnd(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(BitwiseAndMask(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Square(BitwiseAndMask(X1, X0))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Square(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseNot(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BitwiseNot(BinaryInRange(X0)))` | `BitwiseNot(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BitwiseNot(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(BitwiseOr(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 191 | 1 | gray-noise-7:same (param-context 0) |
| `Square(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(BitwiseXor(X0, X1))` | `BitwiseXor(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:zero (param-context 0) |
| `Square(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Close(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(ContourArea(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(ContourArea(BinaryInRange(X0)))` | `ContourArea(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `ContourArea(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(ContourArea(BitwiseNot(X0)))` | `ContourArea(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(ContourArea(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Dilate(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(DistanceTransformAndThresh(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Embossing(BinaryInRange(X0)))` | `BinaryInRange(Embossing(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Erode(BitwiseNot(X0)))` | `Erode(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(FluoTopHat(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Log(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Max(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 191 | 1 | gray-noise-7:same (param-context 0) |
| `Square(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MedianBlur(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Min(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MorphBlackHat(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MorphGradient(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Square(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Square(Sub(X0, X1))` | `Sub(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:zero (param-context 0) |
| `Square(Sub(X1, X0))` | `Sub(X1, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:ones (param-context 0) |
| `Square(X0)` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(AbsoluteDifference2(X0, X1))` | `AbsoluteDifference2(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:zero (param-context 0) |
| `SquareRoot(Add(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BinaryInRange(AbsoluteDifference(X0)))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BinaryInRange(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BinaryInRange(X0))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BitwiseAnd(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(BitwiseAndMask(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(BitwiseAndMask(X1, X0))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseNot(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BitwiseNot(BinaryInRange(X0)))` | `BitwiseNot(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BitwiseNot(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(BitwiseOr(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 75 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(BitwiseXor(X0, X1))` | `BitwiseXor(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:zero (param-context 0) |
| `SquareRoot(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Close(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(ContourArea(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(ContourArea(BinaryInRange(X0)))` | `ContourArea(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `ContourArea(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(ContourArea(BitwiseNot(X0)))` | `ContourArea(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(ContourArea(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Dilate(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(DistanceTransformAndThresh(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Erode(BitwiseNot(X0)))` | `Erode(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(FluoTopHat(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Max(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 75 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MedianBlur(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Min(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 176 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MorphBlackHat(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MorphGradient(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `SquareRoot(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `SquareRoot(Sub(X0, X1))` | `Sub(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:zero (param-context 0) |
| `SquareRoot(Sub(X1, X0))` | `Sub(X1, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:ones (param-context 0) |
| `SquareRoot(X0)` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(Add(X0, X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(FluoTopHat(X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(GaborFilter(BinaryInRange(X0)))` | `AbsoluteDifference(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(Sharpen(X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(Square(X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(SquareRoot(X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(Threshold(X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(ThresholdOtsu(X0))` | `AbsoluteDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Denoizing(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Denoizing(Add(X0, X0))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 144 | 1 | gray-noise-7:same (param-context 0) |
| `Denoizing(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 234 | 1 | gray-noise-7:same (param-context 1) |
| `Denoizing(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Denoizing(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 72 | 1 | real:dent:0:same (param-context 0) |
| `Denoizing(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 90 | 1 | real:dent:0:same (param-context 0) |
| `Denoizing(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 194 | 1 | gray-thin-line-16:same (param-context 1) |
| `Denoizing(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 90 | 1 | real:dent:0:same (param-context 0) |
| `Denoizing(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 191 | 1 | gray-noise-7:same (param-context 1) |
| `Denoizing(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 236 | 1 | gray-thin-line-16:same (param-context 1) |
| `Denoizing(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 72 | 1 | real:dent:0:same (param-context 0) |
| `Denoizing(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 107 | 1 | real:melanoma:0:same (param-context 1) |
| `Denoizing(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 227 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-16:same (param-context 1) |
| `Denoizing(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 239 | 1 | gray-gradient-16:same (param-context 1) |
| `Denoizing(Sharpen(X0))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 223 | 1 | gray-noise-7:same (param-context 0) |
| `Denoizing(Square(X0))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 114 | 1 | gray-noise-7:same (param-context 0) |
| `Denoizing(SquareRoot(X0))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 95 | 1 | gray-noise-7:same (param-context 0) |
| `Denoizing(Threshold(X0))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 229 | 1 | gray-noise-7:same (param-context 0) |
| `Denoizing(ThresholdOtsu(X0))` | `Denoizing(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Add(X0, X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `Close(MorphGradient(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `Dilate(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(AbsoluteDifference(X0)))` | `Dilate(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(BitwiseNot(AbsoluteDifference(X0))))` | `Dilate(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Close(X0))` | `Dilate(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(ContourArea(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(ContourArea(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(ContourArea(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | `Open(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Erode(AbsoluteDifference(X0)))` | `Open(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Erode(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `Open(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Erode(BitwiseNot(X0)))` | `Open(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(Erode(X0))` | `Open(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Dilate(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 0) |
| `Dilate(FillHoles(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `Dilate(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `Dilate(Sharpen(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 150 | 1 | gray-noise-7:same (param-context 0) |
| `Dilate(ThresholdOtsu(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Add(X0, X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(BinaryInRange(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `MorphTopHat(BinaryInRange(BitwiseNot(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(BitwiseNot(AbsoluteDifference(X0)))` | `MorphBlackHat(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(BitwiseNot(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(BitwiseNot(X0))` | `MorphBlackHat(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 0) |
| `MorphTopHat(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 0) |
| `MorphTopHat(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Canny(X0))` | `Canny(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `MorphTopHat(Close(BinaryInRange(X0)))` | `MorphBlackHat(Open(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Close(BitwiseNot(AbsoluteDifference(X0))))` | `MorphBlackHat(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Close(BitwiseNot(X0)))` | `MorphBlackHat(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `MorphBlackHat(Denoizing(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent:0:same (param-context 0) |
| `MorphTopHat(Denoizing(BitwiseNot(X0)))` | `MorphBlackHat(Denoizing(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 1 | real:dent_Conjonctif:0:same (param-context 0) |
| `MorphTopHat(Dilate(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `MorphBlackHat(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Erode(BitwiseNot(X0)))` | `MorphBlackHat(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Exp(BitwiseNot(X0)))` | `MorphBlackHat(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `MorphTopHat(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 0) |
| `MorphTopHat(FluoTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | binary-single-pixel-7:same (param-context 1) |
| `MorphTopHat(FluoTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 230 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `GaborFilter(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(GaborFilter(AbsoluteDifference(X0)))` | `GaborFilter(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(GaborFilter(BinaryInRange(X0)))` | `GaborFilter(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(GaborFilter(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 7 | 1 | gray-gradient-16:same (param-context 3) |
| `MorphTopHat(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 176 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphBlackHat(AbsoluteDifference(X0)))` | `MorphBlackHat(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphBlackHat(X0))` | `MorphBlackHat(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphGradient(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphTopHat(AbsoluteDifference(X0)))` | `MorphTopHat(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Open(X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MorphTopHat(Sharpen(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 246 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Square(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(SquareRoot(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Threshold(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 1 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(ThresholdOtsu(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Pyr(Add(X0, X0))` | `Pyr(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Pyr(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 172 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 208 | 1 | gray-thin-line-16:same (param-context 0) |
| `Pyr(Sharpen(X0))` | `Pyr(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(Square(X0))` | `Pyr(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 64 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(SquareRoot(X0))` | `Pyr(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 63 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(Threshold(X0))` | `Pyr(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 202 | 1 | gray-noise-7:same (param-context 0) |
| `Pyr(ThresholdOtsu(X0))` | `Pyr(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 220 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(Add(X0, X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(Exp(BinaryInRange(X0)))` | `RemoveSmallObjects(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(Exp(BitwiseNot(X0)))` | `RemoveSmallObjects(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(Log(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(Log(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(Log(X0))` | `RemoveSmallObjects(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(Log(X0))` | `RemoveSmallObjects(X0)` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 1) |
| `RemoveSmallObjects(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RelativeDifference(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RelativeDifference(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `RemoveSmallObjects(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(Sharpen(X0))` | `RemoveSmallObjects(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(Square(X0))` | `RemoveSmallObjects(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(SquareRoot(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(SquareRoot(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallObjects(Threshold(X0))` | `RemoveSmallObjects(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(ThresholdOtsu(X0))` | `RemoveSmallObjects(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdAt1(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(AbsoluteDifference(X0)))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BinaryInRange(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BinaryInRange(X0))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseNot(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BitwiseNot(BinaryInRange(X0)))` | `BitwiseNot(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(BinaryInRange(X0)))` | `ContourArea(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `ContourArea(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(BitwiseNot(X0)))` | `ContourArea(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(ContourArea(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Threshold(AbsoluteDifference(X0)))` | `Threshold(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `ThresholdAt1(Threshold(X0))` | `Threshold(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `BitwiseAnd(X0, X0)` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `GaborFilter(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `GaborFilter(Add(X0, X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(BinaryInRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `GaborFilter(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `GaborFilter(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `GaborFilter(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(FluoTopHat(BinaryInRange(X0)))` | `GaborFilter(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `GaborFilter(FluoTopHat(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `GaborFilter(Sharpen(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(Square(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(SquareRoot(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(Threshold(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `GaborFilter(ThresholdOtsu(X0))` | `GaborFilter(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 3) |
| `MedianBlur(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MedianBlur(Add(X0, X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 1 | gray-noise-7:same (param-context 0) |
| `MedianBlur(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `MedianBlur(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `MedianBlur(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 1 | gray-noise-7:same (param-context 0) |
| `MedianBlur(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `MedianBlur(Sharpen(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 148 | 1 | gray-noise-7:same (param-context 0) |
| `MedianBlur(ThresholdOtsu(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 225 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RelativeDifference(Add(X0, X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 143 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RelativeDifference(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 180 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 1 | gray-thin-line-16:same (param-context 0) |
| `RelativeDifference(Sharpen(X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 164 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(Square(X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 128 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(SquareRoot(X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 78 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(Threshold(X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(ThresholdOtsu(X0))` | `RelativeDifference(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 247 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(AbsoluteDifference(BitwiseNot(AbsoluteDifference(X0))))` | `FillHoles(GaussianBlur(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 1 | binary-noise-7:same (param-context 1) |
| `FillHoles(AbsoluteDifference(BitwiseNot(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | binary-noise-7:same (param-context 0) |
| `FillHoles(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(Add(X0, X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `FillHoles(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `FillHoles(ContourArea(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(ContourArea(BitwiseNot(X0)))` | `FillHoles(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `FillHoles(ContourArea(X0))` | `FillHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `FillHoles(Denoizing(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 4-pixel border; tested parameter contexts | 1280 | 255 | 1 | binary-checker-16:same (param-context 1) |
| `FillHoles(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `FillHoles(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `FillHoles(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Exp(X0))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Exp(X0))` | `AbsoluteDifference2(X0, X0)` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `FillHoles(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Log(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(Log(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(Log(X0))` | `FillHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Log(X0))` | `FillHoles(X0)` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 0) |
| `FillHoles(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `FillHoles(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `FillHoles(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `FillHoles(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `FillHoles(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(RelativeDifference(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(RelativeDifference(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(GaussianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(Sharpen(X0))` | `FillHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Sharpen(X0))` | `FillHoles(X0)` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Square(X0))` | `FillHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(Square(X0))` | `FillHoles(X0)` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(SquareRoot(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(SquareRoot(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `FillHoles(Threshold(X0))` | `FillHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `FillHoles(ThresholdOtsu(X0))` | `FillHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(AbsoluteDifference2(X0, X1))` | `AbsoluteDifference2(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 186 | 1 | gray-noise-7:zero (param-context 0) |
| `Sharpen(Add(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BinaryInRange(AbsoluteDifference(X0)))` | `BinaryInRange(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BinaryInRange(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BinaryInRange(BitwiseNot(AbsoluteDifference(X0))))` | `BinaryInRange(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BinaryInRange(BitwiseNot(X0)))` | `BinaryInRange(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BinaryInRange(X0))` | `BinaryInRange(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BitwiseAnd(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 203 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(BitwiseAndMask(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(BitwiseAndMask(X1, X0))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BitwiseNot(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BitwiseNot(BinaryInRange(X0)))` | `BitwiseNot(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BitwiseNot(X0))` | `BitwiseNot(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 177 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(BitwiseOr(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(BitwiseXor(X0, X1))` | `BitwiseXor(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 181 | 1 | gray-noise-7:zero (param-context 0) |
| `Sharpen(Canny(AbsoluteDifference(AbsoluteDifference(X0))))` | `Canny(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Canny(AbsoluteDifference(X0)))` | `Canny(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Canny(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Canny(BinaryInRange(X0)))` | `Canny(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Canny(X0))` | `Canny(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Close(BinaryInRange(X0)))` | `Close(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 174 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(Close(X0))` | `Close(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 171 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(ContourArea(AbsoluteDifference(AbsoluteDifference(X0))))` | `ContourArea(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(ContourArea(AbsoluteDifference(X0)))` | `ContourArea(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(ContourArea(BinaryInRange(X0)))` | `ContourArea(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(ContourArea(BitwiseNot(AbsoluteDifference(X0))))` | `ContourArea(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(ContourArea(BitwiseNot(X0)))` | `ContourArea(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(ContourArea(X0))` | `ContourArea(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Dilate(BinaryInRange(X0)))` | `Dilate(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Dilate(BitwiseNot(X0)))` | `Dilate(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 186 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(Dilate(X0))` | `Dilate(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 189 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(DistanceTransformAndThresh(AbsoluteDifference(X0)))` | `DistanceTransformAndThresh(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(DistanceTransformAndThresh(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(DistanceTransformAndThresh(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(DistanceTransformAndThresh(X0))` | `DistanceTransformAndThresh(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Erode(BinaryInRange(X0)))` | `Erode(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Erode(BitwiseNot(X0)))` | `Erode(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 189 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(Erode(X0))` | `Erode(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 186 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FillHoles(BinaryInRange(X0)))` | `FillHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FillHoles(X0))` | `FillHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `FluoTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FluoTopHat(BinaryInRange(X0)))` | `FluoTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(FluoTopHat(X0))` | `FluoTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 202 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(Max(X0, X1))` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MedianBlur(X0))` | `MedianBlur(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 159 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(Min(X0, X1))` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MorphBlackHat(X0))` | `MorphBlackHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 202 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MorphGradient(X0))` | `MorphGradient(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 188 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(MorphTopHat(X0))` | `MorphTopHat(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Open(BinaryInRange(X0)))` | `Open(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Open(X0))` | `Open(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 174 | 1 | gray-noise-7:same (param-context 0) |
| `Sharpen(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(RemoveSmallObjects(X0))` | `RemoveSmallObjects(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sharpen(Sub(X0, X1))` | `Sub(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 1 | gray-noise-7:zero (param-context 0) |
| `Sharpen(Sub(X1, X0))` | `Sub(X1, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 1 | gray-noise-7:ones (param-context 0) |
| `Sharpen(X0)` | `X0` | exact-binary | binary inputs; tested parameter contexts | 1280 | 177 | 1 | gray-noise-7:same (param-context 0) |
| `BitwiseAndMask(X0, X0)` | `X0` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 0) |
| `RemoveSmallHoles(AbsoluteDifference(BitwiseNot(AbsoluteDifference(X0))))` | `RemoveSmallHoles(GaussianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference2(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Add(X0, X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-thin-line-16:same (param-context 0) |
| `RemoveSmallHoles(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(GaussianBlur(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 4-pixel border; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallHoles(Close(BitwiseNot(X0)))` | `Close(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Denoizing(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallHoles(Denoizing(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallHoles(Denoizing(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-16:same (param-context 1) |
| `RemoveSmallHoles(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Denoizing(BitwiseNot(X0)))` | `RemoveSmallHoles(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallHoles(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Exp(X0))` | `AbsoluteDifference2(X0, X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(GaussianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(GaborFilter(BinaryInRange(X0)))` | `RemoveSmallHoles(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 1 | binary-noise-16:same (param-context 0) |
| `RemoveSmallHoles(Log(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Log(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Log(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Log(X0))` | `RemoveSmallHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Log(X0))` | `RemoveSmallHoles(X0)` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RelativeDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RelativeDifference(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | real:dent:0:same (param-context 1) |
| `RemoveSmallHoles(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RelativeDifference(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RelativeDifference(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(BinaryInRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(RemoveSmallHoles(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Sharpen(X0))` | `RemoveSmallHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Square(X0))` | `RemoveSmallHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(SquareRoot(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(SquareRoot(X0))` | `RemoveSmallHoles(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `RemoveSmallHoles(Threshold(X0))` | `RemoveSmallHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(ThresholdOtsu(X0))` | `RemoveSmallHoles(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(AbsoluteDifference2(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sobel(Add(X0, X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(BitwiseXor(X0, X0))` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 1 | — |
| `Sobel(FluoTopHat(X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(InRange(X0))` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(Sharpen(X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(Square(X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(SquareRoot(X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(Threshold(X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `Sobel(ThresholdOtsu(X0))` | `Sobel(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 1 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Embossing(BinaryInRange(AbsoluteDifference(X0))))` | `Square(Embossing(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdOtsu(Embossing(BinaryInRange(X0)))` | `Square(Embossing(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdOtsu(Embossing(BitwiseNot(X0)))` | `Square(Embossing(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 96 | 0 | gray-noise-7:same (param-context 0) |
| `ThresholdOtsu(Embossing(X0))` | `Square(Embossing(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 146 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(BitwiseAndMask(X0, X1))` | `BinaryInRange(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `BinaryInRange(BitwiseAndMask(X1, X0))` | `BinaryInRange(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `BinaryInRange(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(BitwiseNot(BinaryInRange(X0)))` | `BinaryInRange(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(BitwiseNot(X0))` | `BinaryInRange(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(BitwiseOr(X0, X1))` | `BinaryInRange(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(BitwiseXor(X0, X0))` | `BinaryInRange(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Close(BinaryInRange(X0)))` | `Open(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Close(BitwiseNot(X0)))` | `Open(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Close(X0))` | `Open(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(Close(X0))` | `Open(BinaryInRange(X0))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(ContourArea(BitwiseNot(X0)))` | `BinaryInRange(ContourArea(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Dilate(BinaryInRange(X0)))` | `Erode(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Dilate(BitwiseNot(X0)))` | `Erode(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Dilate(X0))` | `Erode(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(DistanceTransformAndThresh(BitwiseNot(X0)))` | `BinaryInRange(DistanceTransformAndThresh(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Embossing(BitwiseNot(X0)))` | `BinaryInRange(Embossing(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Erode(BinaryInRange(X0)))` | `Dilate(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Erode(BitwiseNot(X0)))` | `Dilate(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Erode(X0))` | `Dilate(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(FluoTopHat(X0))` | `BinaryInRange(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Max(X0, X1))` | `BinaryInRange(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(MedianBlur(X0))` | `MedianBlur(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(Min(X0, X1))` | `BinaryInRange(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `BinaryInRange(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `BinaryInRange(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BinaryInRange(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Open(BinaryInRange(X0)))` | `Close(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(Open(X0))` | `Close(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BinaryInRange(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BinaryInRange(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallObjects(BinaryInRange(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BinaryInRange(RemoveSmallHoles(X0))` | `RemoveSmallObjects(BinaryInRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Canny(BitwiseAndMask(X0, X1))` | `Canny(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Canny(BitwiseAndMask(X1, X0))` | `Canny(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `Canny(BitwiseOr(X0, X1))` | `Canny(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Canny(BitwiseXor(X0, X1))` | `Canny(AbsoluteDifference2(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Canny(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | `ContourArea(Canny(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 0) |
| `Canny(Max(X0, X1))` | `Canny(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Canny(Min(X0, X1))` | `Canny(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Canny(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallObjects(Canny(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 1) |
| `Open(BinaryInRange(BitwiseNot(X0)))` | `Open(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Open(BitwiseAndMask(X0, X1))` | `Open(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `Open(BitwiseAndMask(X1, X0))` | `Open(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:ones (param-context 0) |
| `Open(BitwiseOr(X0, X1))` | `Open(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `Open(Erode(X0))` | `Erode(Erode(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 114 | 0 | gray-noise-7:same (param-context 0) |
| `Open(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `Exp(Close(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Exp(BinaryInRange(X0)))` | `Exp(Close(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Exp(BitwiseNot(X0)))` | `Exp(Close(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 0 | gray-noise-7:same (param-context 0) |
| `Open(Exp(X0))` | `Exp(Close(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 244 | 0 | gray-noise-7:same (param-context 0) |
| `Open(FluoTopHat(X0))` | `Open(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Open(Max(X0, X1))` | `Open(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `Open(Min(X0, X1))` | `Open(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 117 | 0 | gray-noise-7:independent (param-context 0) |
| `Open(RemoveSmallObjects(AbsoluteDifference(X0)))` | `RemoveSmallObjects(Open(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 4) |
| `Open(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Open(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent_Desmodonte:0:same (param-context 1) |
| `Open(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(Open(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(RemoveSmallObjects(X0))` | `RemoveSmallObjects(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | `Square(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Square(AbsoluteDifference(X0)))` | `Square(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Square(X0))` | `Square(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `SquareRoot(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(SquareRoot(AbsoluteDifference(X0)))` | `SquareRoot(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(SquareRoot(X0))` | `SquareRoot(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Threshold(AbsoluteDifference(X0)))` | `Threshold(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Open(Threshold(X0))` | `Threshold(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Sub(X0, X0)` | `BitwiseXor(X0, X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(BinaryInRange(BitwiseNot(X0)))` | `BitwiseNot(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(BitwiseAndMask(X0, X1))` | `BitwiseNot(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `BitwiseNot(BitwiseAndMask(X1, X0))` | `BitwiseNot(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:ones (param-context 0) |
| `BitwiseNot(BitwiseOr(X0, X1))` | `BitwiseNot(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `Open(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Close(AbsoluteDifference(X0)))` | `Open(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Close(BinaryInRange(AbsoluteDifference(X0))))` | `Open(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Close(BinaryInRange(X0)))` | `Open(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Close(X0))` | `Open(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Denoizing(AbsoluteDifference(AbsoluteDifference(X0))))` | `Denoizing(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 0 | real:dent:0:same (param-context 0) |
| `BitwiseNot(Denoizing(AbsoluteDifference(X0)))` | `Denoizing(BitwiseNot(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 0 | real:dent:0:same (param-context 0) |
| `BitwiseNot(Denoizing(BinaryInRange(AbsoluteDifference(X0))))` | `Denoizing(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Denoizing(BinaryInRange(X0)))` | `Denoizing(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Denoizing(X0))` | `Denoizing(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 0 | real:dent:0:same (param-context 0) |
| `BitwiseNot(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `Erode(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Dilate(AbsoluteDifference(X0)))` | `Erode(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Dilate(BinaryInRange(X0)))` | `Erode(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Dilate(X0))` | `Erode(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | `Dilate(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Erode(AbsoluteDifference(X0)))` | `Dilate(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Erode(BinaryInRange(X0)))` | `Dilate(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Erode(X0))` | `Dilate(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(FillHoles(AbsoluteDifference(X0)))` | `BinaryInRange(FillHoles(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | binary-noise-7:same (param-context 3) |
| `BitwiseNot(Max(X0, X1))` | `BitwiseNot(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `MedianBlur(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(MedianBlur(AbsoluteDifference(X0)))` | `MedianBlur(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(MedianBlur(X0))` | `MedianBlur(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Min(X0, X1))` | `BitwiseNot(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 122 | 0 | gray-noise-7:independent (param-context 0) |
| `BitwiseNot(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | `Close(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Open(AbsoluteDifference(X0)))` | `Close(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Close(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Open(BinaryInRange(X0)))` | `Close(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Open(X0))` | `Close(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `BinaryInRange(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallHoles(AbsoluteDifference(X0)))` | `BinaryInRange(RemoveSmallHoles(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallObjects(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallHoles(X0))` | `RemoveSmallObjects(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(BitwiseNot(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallHoles(BitwiseNot(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(RemoveSmallObjects(X0))` | `RemoveSmallHoles(BitwiseNot(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseNot(Sharpen(AbsoluteDifference(AbsoluteDifference(X0))))` | `Sharpen(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Sharpen(AbsoluteDifference(X0)))` | `Sharpen(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseNot(Sharpen(X0))` | `Sharpen(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ContourArea(BinaryInRange(BitwiseNot(X0)))` | `ContourArea(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `ContourArea(BitwiseAndMask(X0, X1))` | `ContourArea(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `ContourArea(BitwiseAndMask(X1, X0))` | `ContourArea(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `ContourArea(BitwiseOr(X0, X1))` | `ContourArea(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 0) |
| `ContourArea(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(ContourArea(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ContourArea(Max(X0, X1))` | `ContourArea(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 0) |
| `ContourArea(Min(X0, X1))` | `ContourArea(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `ContourArea(Pyr(AbsoluteDifference(X0)))` | `ContourArea(GaussianBlur(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `DistanceTransform(BinaryInRange(BitwiseNot(X0)))` | `DistanceTransform(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `DistanceTransform(BitwiseAndMask(X0, X1))` | `DistanceTransform(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `DistanceTransform(BitwiseAndMask(X1, X0))` | `DistanceTransform(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransform(BitwiseNot(BinaryInRange(X0)))` | `DistanceTransform(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `DistanceTransform(BitwiseOr(X0, X1))` | `DistanceTransform(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransform(Erode(X0))` | `Erode(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `DistanceTransform(Max(X0, X1))` | `DistanceTransform(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransform(Mean(X0, X1))` | `DistanceTransform(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `DistanceTransform(Min(X0, X1))` | `DistanceTransform(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `GaussianBlur(BinaryInRange(BitwiseNot(X0)))` | `GaussianBlur(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(BitwiseAndMask(X0, X1))` | `GaussianBlur(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 204 | 0 | gray-noise-7:independent (param-context 0) |
| `GaussianBlur(BitwiseAndMask(X1, X0))` | `GaussianBlur(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 221 | 0 | gray-noise-7:ones (param-context 0) |
| `GaussianBlur(BitwiseOr(X0, X1))` | `GaussianBlur(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 119 | 0 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(Max(X0, X1))` | `GaussianBlur(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 119 | 0 | gray-noise-7:same (param-context 0) |
| `GaussianBlur(Min(X0, X1))` | `GaussianBlur(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 79 | 0 | gray-noise-7:independent (param-context 0) |
| `InRange(Embossing(BitwiseNot(X0)))` | `InRange(Embossing(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 0 | gray-noise-7:same (param-context 0) |
| `InRange(Threshold(AbsoluteDifference(X0)))` | `Threshold(InRange(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 1) |
| `Kirsch(BinaryInRange(BitwiseNot(X0)))` | `Kirsch(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Kirsch(BitwiseAndMask(X0, X1))` | `Kirsch(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Kirsch(BitwiseAndMask(X1, X0))` | `Kirsch(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `Kirsch(BitwiseNot(BinaryInRange(X0)))` | `Kirsch(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `Kirsch(BitwiseOr(X0, X1))` | `Kirsch(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 0 | gray-noise-7:same (param-context 0) |
| `Kirsch(Max(X0, X1))` | `Kirsch(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 0 | gray-noise-7:same (param-context 0) |
| `Kirsch(Min(X0, X1))` | `Kirsch(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 191 | 0 | gray-noise-7:independent (param-context 0) |
| `AbsoluteDifference2(X1, X0)` | `AbsoluteDifference2(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Add(X1, X0)` | `Add(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Embossing(BinaryInRange(BitwiseNot(X0)))` | `Embossing(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Embossing(BitwiseAndMask(X0, X1))` | `Embossing(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Embossing(BitwiseAndMask(X1, X0))` | `Embossing(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `Embossing(BitwiseOr(X0, X1))` | `Embossing(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Embossing(FluoTopHat(X0))` | `FluoTopHat(Embossing(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Embossing(Max(X0, X1))` | `Embossing(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Embossing(Min(X0, X1))` | `Embossing(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 0 | gray-noise-7:independent (param-context 0) |
| `Exp(BinaryInRange(BitwiseNot(X0)))` | `Exp(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 74 | 0 | gray-noise-7:same (param-context 0) |
| `Exp(BitwiseAndMask(X0, X1))` | `Exp(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Exp(BitwiseAndMask(X1, X0))` | `Exp(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `Exp(BitwiseOr(X0, X1))` | `Exp(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 248 | 0 | gray-noise-7:same (param-context 0) |
| `Exp(Max(X0, X1))` | `Exp(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 250 | 0 | gray-noise-7:same (param-context 0) |
| `Exp(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(Exp(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Exp(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(Exp(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Exp(MedianBlur(X0))` | `MedianBlur(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 224 | 0 | gray-noise-7:same (param-context 0) |
| `Exp(Min(X0, X1))` | `Exp(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Exp(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Close(Exp(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Exp(Open(BinaryInRange(X0)))` | `Close(Exp(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Exp(Open(X0))` | `Close(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(BinaryInRange(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(BinaryInRange(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(BitwiseAndMask(X0, X1))` | `FluoTopHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `FluoTopHat(BitwiseAndMask(X1, X0))` | `FluoTopHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `FluoTopHat(BitwiseNot(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(BitwiseOr(X0, X1))` | `FluoTopHat(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(Erode(X0))` | `Erode(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(Exp(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(FluoTopHat(BinaryInRange(X0)))` | `DistanceTransformAndThresh(FluoTopHat(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `FluoTopHat(Max(X0, X1))` | `FluoTopHat(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `DistanceTransformAndThresh(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `FluoTopHat(Min(X0, X1))` | `FluoTopHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 122 | 0 | gray-noise-7:independent (param-context 0) |
| `FluoTopHat(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 0) |
| `FluoTopHat(Open(X0))` | `Open(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(RelativeDifference(X0))` | `RelativeDifference(FluoTopHat(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FluoTopHat(RemoveSmallObjects(X0))` | `RemoveSmallObjects(DistanceTransform(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 0) |
| `Laplacian(BinaryInRange(BitwiseNot(X0)))` | `Laplacian(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Laplacian(BitwiseAndMask(X0, X1))` | `Laplacian(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Laplacian(BitwiseAndMask(X1, X0))` | `Laplacian(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `Laplacian(BitwiseNot(BinaryInRange(X0)))` | `Laplacian(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `Laplacian(BitwiseOr(X0, X1))` | `Laplacian(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Laplacian(Max(X0, X1))` | `Laplacian(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Laplacian(Min(X0, X1))` | `Laplacian(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphBlackHat(BitwiseAndMask(X0, X1))` | `MorphBlackHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphBlackHat(BitwiseAndMask(X1, X0))` | `MorphBlackHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 0 | gray-noise-7:ones (param-context 0) |
| `MorphBlackHat(BitwiseOr(X0, X1))` | `MorphBlackHat(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 125 | 0 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(BitwiseXor(X0, X1))` | `MorphTopHat(AbsoluteDifference2(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 219 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphBlackHat(Max(X0, X1))` | `MorphBlackHat(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 125 | 0 | gray-noise-7:same (param-context 0) |
| `MorphBlackHat(Min(X0, X1))` | `MorphBlackHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 122 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphBlackHat(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallObjects(MorphBlackHat(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 3) |
| `MorphBlackHat(RemoveSmallHoles(X0))` | `RemoveSmallObjects(MorphBlackHat(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `MorphGradient(BitwiseAndMask(X0, X1))` | `MorphGradient(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphGradient(BitwiseAndMask(X1, X0))` | `MorphGradient(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 253 | 0 | gray-noise-7:ones (param-context 0) |
| `MorphGradient(BitwiseOr(X0, X1))` | `MorphGradient(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 121 | 0 | gray-noise-7:same (param-context 0) |
| `MorphGradient(BitwiseXor(X0, X1))` | `MorphGradient(AbsoluteDifference2(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 206 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphGradient(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(Canny(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 0) |
| `MorphGradient(Canny(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(Canny(BinaryInRange(AbsoluteDifference(X0))))` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 0) |
| `MorphGradient(Canny(BinaryInRange(X0)))` | `Dilate(Canny(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(Canny(X0))` | `Dilate(Canny(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 0) |
| `MorphGradient(Erode(X0))` | `Open(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 0 | gray-noise-7:same (param-context 0) |
| `MorphGradient(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `Dilate(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(GaborFilter(AbsoluteDifference(X0)))` | `Dilate(GaborFilter(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(GaborFilter(BinaryInRange(X0)))` | `Dilate(GaborFilter(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(GaborFilter(X0))` | `Dilate(GaborFilter(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 7 | 0 | gray-gradient-16:same (param-context 3) |
| `MorphGradient(Max(X0, X1))` | `MorphGradient(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 121 | 0 | gray-noise-7:same (param-context 0) |
| `MorphGradient(Min(X0, X1))` | `MorphGradient(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 115 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphGradient(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `Dilate(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphBlackHat(AbsoluteDifference(X0)))` | `Dilate(MorphBlackHat(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphBlackHat(BinaryInRange(X0)))` | `Dilate(MorphBlackHat(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphBlackHat(X0))` | `Dilate(MorphBlackHat(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `Dilate(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphTopHat(AbsoluteDifference(X0)))` | `Dilate(MorphTopHat(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `Dilate(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphTopHat(BinaryInRange(X0)))` | `Dilate(MorphTopHat(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphGradient(MorphTopHat(X0))` | `Dilate(MorphTopHat(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RobertCross(BitwiseAndMask(X0, X1))` | `RobertCross(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `RobertCross(BitwiseAndMask(X1, X0))` | `RobertCross(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `RobertCross(BitwiseOr(X0, X1))` | `RobertCross(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 249 | 0 | gray-noise-7:same (param-context 0) |
| `RobertCross(BitwiseXor(X0, X1))` | `RobertCross(AbsoluteDifference2(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 246 | 0 | gray-noise-7:independent (param-context 0) |
| `RobertCross(Max(X0, X1))` | `RobertCross(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 231 | 0 | gray-noise-7:same (param-context 0) |
| `RobertCross(Min(X0, X1))` | `RobertCross(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Threshold(Embossing(BinaryInRange(AbsoluteDifference(X0))))` | `Square(Embossing(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 1) |
| `Threshold(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `FluoTopHat(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Threshold(RobertCross(BinaryInRange(X0)))` | `DistanceTransformAndThresh(RobertCross(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `BitwiseOr(X0, X1)` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseOr(X1, X0)` | `BitwiseOr(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(BinaryInRange(BitwiseNot(X0)))` | `Close(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Close(BitwiseAndMask(X0, X1))` | `Close(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `Close(BitwiseAndMask(X1, X0))` | `Close(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 0 | gray-noise-7:ones (param-context 0) |
| `Close(BitwiseOr(X0, X1))` | `Close(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 0 | gray-noise-7:same (param-context 0) |
| `Close(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `Log(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Log(AbsoluteDifference(X0)))` | `Log(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Log(BinaryInRange(AbsoluteDifference(X0))))` | `Log(Close(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Log(BinaryInRange(X0)))` | `Log(Close(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Log(X0))` | `Log(Close(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Max(X0, X1))` | `Close(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 0 | gray-noise-7:same (param-context 0) |
| `Close(Min(X0, X1))` | `Close(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 121 | 0 | gray-noise-7:independent (param-context 0) |
| `Close(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(Close(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent_Desmodonte:0:same (param-context 3) |
| `Close(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(Close(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 4) |
| `Close(RemoveSmallHoles(X0))` | `RemoveSmallHoles(Close(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 4) |
| `Close(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | `Square(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Square(AbsoluteDifference(X0)))` | `Square(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Square(X0))` | `Square(Close(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `SquareRoot(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(SquareRoot(AbsoluteDifference(X0)))` | `SquareRoot(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(SquareRoot(X0))` | `SquareRoot(Close(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Threshold(AbsoluteDifference(X0)))` | `Threshold(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Close(Threshold(X0))` | `Threshold(Close(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransformAndThresh(BinaryInRange(BitwiseNot(X0)))` | `DistanceTransformAndThresh(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(BitwiseAndMask(X0, X1))` | `DistanceTransformAndThresh(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `DistanceTransformAndThresh(BitwiseAndMask(X1, X0))` | `DistanceTransformAndThresh(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransformAndThresh(BitwiseNot(BinaryInRange(X0)))` | `DistanceTransformAndThresh(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `DistanceTransformAndThresh(BitwiseOr(X0, X1))` | `DistanceTransformAndThresh(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransformAndThresh(Erode(BinaryInRange(AbsoluteDifference(X0))))` | `Erode(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `DistanceTransformAndThresh(Erode(BinaryInRange(X0)))` | `Erode(DistanceTransformAndThresh(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `DistanceTransformAndThresh(Erode(X0))` | `Erode(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `DistanceTransformAndThresh(Max(X0, X1))` | `DistanceTransformAndThresh(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransformAndThresh(Mean(X0, X1))` | `DistanceTransformAndThresh(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `DistanceTransformAndThresh(Min(X0, X1))` | `DistanceTransformAndThresh(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `DistanceTransformAndThresh(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent_Conjonctif:0:same (param-context 1) |
| `DistanceTransformAndThresh(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(DistanceTransformAndThresh(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `DistanceTransformAndThresh(MorphTopHat(X0))` | `MorphTopHat(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `DistanceTransformAndThresh(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent_Conjonctif:0:same (param-context 1) |
| `DistanceTransformAndThresh(Open(BinaryInRange(X0)))` | `Open(DistanceTransformAndThresh(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `DistanceTransformAndThresh(Open(X0))` | `Open(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 4) |
| `DistanceTransformAndThresh(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(DistanceTransformAndThresh(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 1) |
| `DistanceTransformAndThresh(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(DistanceTransform(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `DistanceTransformAndThresh(RemoveSmallObjects(X0))` | `RemoveSmallObjects(DistanceTransform(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `Erode(BinaryInRange(BitwiseNot(X0)))` | `Erode(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Erode(BitwiseAndMask(X0, X1))` | `Erode(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `Erode(BitwiseAndMask(X1, X0))` | `Erode(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:ones (param-context 0) |
| `Erode(BitwiseOr(X0, X1))` | `Erode(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `Erode(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `Exp(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Exp(BinaryInRange(X0)))` | `Exp(Dilate(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Exp(BitwiseNot(X0)))` | `Exp(Dilate(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 250 | 0 | gray-noise-7:same (param-context 0) |
| `Erode(Exp(X0))` | `Exp(Dilate(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 244 | 0 | gray-noise-7:same (param-context 0) |
| `Erode(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | `FillHoles(Erode(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 0) |
| `Erode(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `FluoTopHat(Erode(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 0) |
| `Erode(FluoTopHat(X0))` | `Erode(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Erode(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `Log(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Log(AbsoluteDifference(X0)))` | `Log(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Log(BinaryInRange(AbsoluteDifference(X0))))` | `Log(Erode(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Log(BinaryInRange(X0)))` | `Log(Erode(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Log(X0))` | `Log(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Max(X0, X1))` | `Erode(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `Erode(Min(X0, X1))` | `Erode(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 117 | 0 | gray-noise-7:independent (param-context 0) |
| `Erode(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(Erode(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `Erode(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | `Square(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Square(AbsoluteDifference(X0)))` | `Square(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Square(X0))` | `Square(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `SquareRoot(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(SquareRoot(AbsoluteDifference(X0)))` | `SquareRoot(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(SquareRoot(X0))` | `SquareRoot(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Threshold(AbsoluteDifference(X0)))` | `Threshold(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Erode(Threshold(X0))` | `Threshold(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(AbsoluteDifference2(X0, X0))` | `Log(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 0 | gray-noise-7:same (param-context 0) |
| `Log(BinaryInRange(BitwiseNot(X0)))` | `Log(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 0 | gray-noise-7:same (param-context 0) |
| `Log(BitwiseAndMask(X0, X1))` | `Log(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 0 | gray-noise-7:independent (param-context 0) |
| `Log(BitwiseAndMask(X1, X0))` | `Log(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 5 | 0 | gray-noise-7:ones (param-context 0) |
| `Log(BitwiseOr(X0, X1))` | `Log(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 0 | gray-noise-7:same (param-context 0) |
| `Log(Max(X0, X1))` | `Log(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 1 | 0 | gray-noise-7:same (param-context 0) |
| `Log(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `MedianBlur(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MedianBlur(AbsoluteDifference(X0)))` | `MedianBlur(Log(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `MedianBlur(Log(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MedianBlur(BinaryInRange(X0)))` | `MedianBlur(Log(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MedianBlur(X0))` | `MedianBlur(Log(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(Min(X0, X1))` | `Log(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 4 | 0 | gray-noise-7:independent (param-context 0) |
| `Log(MorphBlackHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphBlackHat(Log(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MorphBlackHat(BinaryInRange(X0)))` | `MorphBlackHat(Log(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MorphBlackHat(X0))` | `MorphBlackHat(Log(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 4 | 0 | gray-noise-7:same (param-context 0) |
| `Log(MorphGradient(BinaryInRange(AbsoluteDifference(X0))))` | `MorphGradient(Log(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MorphGradient(BinaryInRange(X0)))` | `MorphGradient(Log(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MorphGradient(X0))` | `MorphGradient(Log(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 4 | 0 | gray-noise-7:same (param-context 0) |
| `Log(MorphTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `MorphTopHat(Log(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MorphTopHat(BinaryInRange(X0)))` | `MorphTopHat(Log(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(MorphTopHat(X0))` | `MorphTopHat(Log(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 4 | 0 | gray-noise-7:same (param-context 0) |
| `Log(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | `Open(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(Open(AbsoluteDifference(X0)))` | `Open(Log(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(Open(BinaryInRange(AbsoluteDifference(X0))))` | `Open(Log(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(Open(BinaryInRange(X0)))` | `Open(Log(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Log(Open(X0))` | `Open(Log(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Max(X0, X1)` | `Add(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 127 | 0 | gray-noise-7:same (param-context 0) |
| `Max(X1, X0)` | `Max(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Mean(X1, X0)` | `Mean(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Min(X0, X1)` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 122 | 0 | gray-noise-7:independent (param-context 0) |
| `Min(X1, X0)` | `Min(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Square(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `FluoTopHat(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Square(FluoTopHat(BinaryInRange(X0)))` | `FluoTopHat(FluoTopHat(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `AbsoluteDifference(AbsoluteDifference2(X0, X0))` | `AbsoluteDifference(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(BinaryInRange(BitwiseNot(X0)))` | `AbsoluteDifference(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(BitwiseAndMask(X0, X1))` | `AbsoluteDifference(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `AbsoluteDifference(BitwiseAndMask(X1, X0))` | `AbsoluteDifference(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `AbsoluteDifference(BitwiseNot(BinaryInRange(X0)))` | `AbsoluteDifference(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 232 | 0 | gray-noise-7:same (param-context 3) |
| `AbsoluteDifference(BitwiseOr(X0, X1))` | `AbsoluteDifference(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(BitwiseXor(X0, X0))` | `AbsoluteDifference(AbsoluteDifference2(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `AbsoluteDifference(Max(X0, X1))` | `AbsoluteDifference(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `AbsoluteDifference(Min(X0, X1))` | `AbsoluteDifference(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Denoizing(BinaryInRange(BitwiseNot(X0)))` | `Denoizing(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Denoizing(BitwiseAndMask(X0, X1))` | `Denoizing(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `Denoizing(BitwiseAndMask(X1, X0))` | `Denoizing(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:ones (param-context 0) |
| `Denoizing(BitwiseOr(X0, X1))` | `Denoizing(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 144 | 0 | gray-noise-7:same (param-context 0) |
| `Denoizing(Max(X0, X1))` | `Denoizing(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 144 | 0 | gray-noise-7:same (param-context 0) |
| `Denoizing(Min(X0, X1))` | `Denoizing(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 122 | 0 | gray-noise-7:independent (param-context 0) |
| `Dilate(BinaryInRange(BitwiseNot(X0)))` | `Dilate(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(BitwiseAndMask(X0, X1))` | `Dilate(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `Dilate(BitwiseAndMask(X1, X0))` | `Dilate(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 0 | gray-noise-7:ones (param-context 0) |
| `Dilate(BitwiseOr(X0, X1))` | `Dilate(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(Dilate(BinaryInRange(X0)))` | `Close(Dilate(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(Dilate(BitwiseNot(X0)))` | `Close(Dilate(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 114 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | `Close(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent_Desmodonte:0:same (param-context 1) |
| `Dilate(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `Close(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `Dilate(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `Exp(Erode(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Exp(BinaryInRange(X0)))` | `Exp(Erode(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Exp(BitwiseNot(X0)))` | `Exp(Erode(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(Exp(X0))` | `Exp(Erode(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(FillHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(FillHoles(AbsoluteDifference(X0)))` | `FillHoles(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `Log(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Log(AbsoluteDifference(X0)))` | `Log(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Log(BinaryInRange(AbsoluteDifference(X0))))` | `Log(Dilate(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Log(BinaryInRange(X0)))` | `Log(Dilate(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Log(X0))` | `Log(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Max(X0, X1))` | `Dilate(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 0 | gray-noise-7:same (param-context 0) |
| `Dilate(Min(X0, X1))` | `Dilate(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 121 | 0 | gray-noise-7:independent (param-context 0) |
| `Dilate(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 0) |
| `Dilate(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 1) |
| `Dilate(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(Dilate(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 3) |
| `Dilate(RemoveSmallHoles(X0))` | `RemoveSmallHoles(Dilate(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `Dilate(RemoveSmallHoles(X0))` | `RemoveSmallHoles(Dilate(X0))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `Dilate(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `Close(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 1) |
| `Dilate(RemoveSmallObjects(AbsoluteDifference(X0)))` | `Close(RemoveSmallObjects(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 1) |
| `Dilate(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | `Square(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Square(AbsoluteDifference(X0)))` | `Square(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Square(X0))` | `Square(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `SquareRoot(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(SquareRoot(AbsoluteDifference(X0)))` | `SquareRoot(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(SquareRoot(X0))` | `SquareRoot(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Threshold(AbsoluteDifference(X0)))` | `Threshold(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `Dilate(Threshold(X0))` | `Threshold(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MorphTopHat(BitwiseAndMask(X0, X1))` | `MorphTopHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphTopHat(BitwiseAndMask(X1, X0))` | `MorphTopHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 252 | 0 | gray-noise-7:ones (param-context 0) |
| `MorphTopHat(BitwiseOr(X0, X1))` | `MorphTopHat(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 0 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(BitwiseXor(X0, X1))` | `MorphBlackHat(AbsoluteDifference2(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 244 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphTopHat(Erode(X0))` | `Erode(DistanceTransformAndThresh(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Max(X0, X1))` | `MorphTopHat(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 0 | gray-noise-7:same (param-context 0) |
| `MorphTopHat(Min(X0, X1))` | `MorphTopHat(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 121 | 0 | gray-noise-7:independent (param-context 0) |
| `MorphTopHat(RemoveSmallObjects(BinaryInRange(X0)))` | `RemoveSmallObjects(MorphTopHat(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 6) |
| `MorphTopHat(RemoveSmallObjects(X0))` | `RemoveSmallObjects(MorphTopHat(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Pyr(BinaryInRange(BitwiseNot(X0)))` | `Pyr(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Pyr(BitwiseAndMask(X0, X1))` | `Pyr(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 219 | 0 | gray-noise-7:independent (param-context 0) |
| `Pyr(BitwiseAndMask(X1, X0))` | `Pyr(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 230 | 0 | gray-noise-7:ones (param-context 0) |
| `Pyr(BitwiseOr(X0, X1))` | `Pyr(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 0 | gray-noise-7:same (param-context 0) |
| `Pyr(Max(X0, X1))` | `Pyr(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 124 | 0 | gray-noise-7:same (param-context 0) |
| `Pyr(Min(X0, X1))` | `Pyr(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 83 | 0 | gray-noise-7:independent (param-context 0) |
| `RemoveSmallObjects(AbsoluteDifference2(X0, X0))` | `RemoveSmallObjects(Exp(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(BinaryInRange(BitwiseNot(X0)))` | `RemoveSmallObjects(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(BitwiseAndMask(X0, X1))` | `RemoveSmallObjects(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `RemoveSmallObjects(BitwiseAndMask(X1, X0))` | `RemoveSmallObjects(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallObjects(BitwiseOr(X0, X1))` | `RemoveSmallObjects(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallObjects(Dilate(AbsoluteDifference(X0)))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(DistanceTransformAndThresh(BinaryInRange(X0)))` | `RemoveSmallObjects(DistanceTransform(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 1) |
| `RemoveSmallObjects(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `Open(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 1) |
| `RemoveSmallObjects(DistanceTransformAndThresh(BitwiseNot(X0)))` | `RemoveSmallObjects(DistanceTransform(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallObjects(DistanceTransformAndThresh(X0))` | `RemoveSmallObjects(DistanceTransform(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallObjects(FluoTopHat(X0))` | `RemoveSmallObjects(DistanceTransform(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallObjects(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallObjects(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 1) |
| `RemoveSmallObjects(GaussianBlur(AbsoluteDifference(X0)))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallObjects(Max(X0, X1))` | `RemoveSmallObjects(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallObjects(Mean(X0, X1))` | `RemoveSmallObjects(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `RemoveSmallObjects(Mean(X0, X1))` | `RemoveSmallObjects(Add(X0, X1))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `RemoveSmallObjects(Min(X0, X1))` | `RemoveSmallObjects(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallObjects(Pyr(AbsoluteDifference(X0)))` | `RemoveSmallObjects(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `ThresholdAt1(AbsoluteDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(AbsoluteDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference(AbsoluteDifference(X0)))` | `Threshold(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(AbsoluteDifference(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference(BinaryInRange(X0)))` | `Threshold(AbsoluteDifference(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(AbsoluteDifference(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference(BitwiseNot(X0)))` | `Threshold(AbsoluteDifference(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference(X0))` | `Threshold(AbsoluteDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(AbsoluteDifference2(X0, X1))` | `Threshold(AbsoluteDifference2(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Add(X0, X0))` | `Threshold(Add(X0, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Add(X0, X1))` | `Threshold(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseAnd(X0, X1))` | `Threshold(BitwiseAnd(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseAndMask(X0, X1))` | `Threshold(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseAndMask(X1, X0))` | `Threshold(BitwiseAndMask(X1, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(BitwiseNot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseNot(AbsoluteDifference(X0)))` | `Threshold(BitwiseNot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseNot(X0))` | `Threshold(BitwiseNot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseOr(X0, X1))` | `Threshold(BitwiseOr(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(BitwiseXor(X0, X1))` | `Threshold(BitwiseXor(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Close(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Close(AbsoluteDifference(X0)))` | `Threshold(Close(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Close(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(Close(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Close(BitwiseNot(X0)))` | `Threshold(Close(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Close(X0))` | `Threshold(Close(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Denoizing(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(AbsoluteDifference(X0)))` | `Threshold(Denoizing(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Denoizing(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(BinaryInRange(X0)))` | `Threshold(Denoizing(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(Denoizing(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(BitwiseNot(X0)))` | `Threshold(Denoizing(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Denoizing(X0))` | `Threshold(Denoizing(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Dilate(AbsoluteDifference(X0)))` | `Threshold(Dilate(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(Dilate(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Dilate(BitwiseNot(X0)))` | `Threshold(Dilate(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Dilate(X0))` | `Threshold(Dilate(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(DistanceTransform(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(AbsoluteDifference(X0)))` | `Threshold(DistanceTransform(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(DistanceTransform(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(BinaryInRange(X0)))` | `Threshold(DistanceTransform(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(DistanceTransform(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(BitwiseNot(X0)))` | `Threshold(DistanceTransform(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(DistanceTransform(X0))` | `Threshold(DistanceTransform(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Embossing(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(AbsoluteDifference(X0)))` | `Threshold(Embossing(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Embossing(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(BinaryInRange(X0)))` | `Threshold(Embossing(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(Embossing(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(BitwiseNot(X0)))` | `Threshold(Embossing(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Embossing(X0))` | `Threshold(Embossing(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Erode(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Erode(AbsoluteDifference(X0)))` | `Threshold(Erode(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Erode(BitwiseNot(AbsoluteDifference(X0))))` | `Threshold(Erode(BitwiseNot(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Erode(BitwiseNot(X0)))` | `Threshold(Erode(BitwiseNot(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Erode(X0))` | `Threshold(Erode(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Exp(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Exp(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Exp(AbsoluteDifference(X0)))` | `Threshold(Exp(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Exp(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Exp(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Exp(BinaryInRange(X0)))` | `Threshold(Exp(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Exp(X0))` | `Threshold(Exp(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(FluoTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(FluoTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(FluoTopHat(AbsoluteDifference(X0)))` | `Threshold(FluoTopHat(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | `FluoTopHat(FluoTopHat(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(FluoTopHat(BinaryInRange(X0)))` | `Threshold(FluoTopHat(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(FluoTopHat(X0))` | `Threshold(FluoTopHat(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(GaborFilter(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaborFilter(AbsoluteDifference(X0)))` | `Threshold(GaborFilter(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaborFilter(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(GaborFilter(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaborFilter(BinaryInRange(X0)))` | `Threshold(GaborFilter(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaborFilter(X0))` | `Threshold(GaborFilter(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaussianBlur(AbsoluteDifference(X0)))` | `Threshold(GaussianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaussianBlur(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(GaussianBlur(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaussianBlur(BinaryInRange(X0)))` | `Threshold(GaussianBlur(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(GaussianBlur(X0))` | `Threshold(GaussianBlur(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(InRange(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(InRange(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(InRange(AbsoluteDifference(X0)))` | `Threshold(InRange(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(InRange(X0))` | `Threshold(InRange(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Kirsch(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Kirsch(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Kirsch(AbsoluteDifference(X0)))` | `Threshold(Kirsch(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Kirsch(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Kirsch(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Kirsch(BinaryInRange(X0)))` | `Threshold(Kirsch(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Kirsch(X0))` | `Threshold(Kirsch(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Laplacian(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Laplacian(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Laplacian(AbsoluteDifference(X0)))` | `Threshold(Laplacian(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Laplacian(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Laplacian(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Laplacian(BinaryInRange(X0)))` | `Threshold(Laplacian(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Laplacian(X0))` | `Threshold(Laplacian(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Log(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Log(AbsoluteDifference(X0)))` | `Threshold(Log(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Log(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Log(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Log(BinaryInRange(X0)))` | `Threshold(Log(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Log(X0))` | `Threshold(Log(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Max(X0, X1))` | `Threshold(Max(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Mean(X0, X1))` | `Threshold(Mean(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MedianBlur(AbsoluteDifference(X0)))` | `Threshold(MedianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MedianBlur(X0))` | `Threshold(MedianBlur(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Min(X0, X1))` | `Threshold(Min(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(MorphBlackHat(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphBlackHat(AbsoluteDifference(X0)))` | `Threshold(MorphBlackHat(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphBlackHat(X0))` | `Threshold(MorphBlackHat(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphGradient(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(MorphGradient(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphGradient(AbsoluteDifference(X0)))` | `Threshold(MorphGradient(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphGradient(X0))` | `Threshold(MorphGradient(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(MorphTopHat(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphTopHat(AbsoluteDifference(X0)))` | `Threshold(MorphTopHat(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(MorphTopHat(X0))` | `Threshold(MorphTopHat(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Open(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Open(AbsoluteDifference(X0)))` | `Threshold(Open(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Open(X0))` | `Threshold(Open(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Pyr(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Pyr(AbsoluteDifference(X0)))` | `Threshold(Pyr(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Pyr(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Pyr(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Pyr(BinaryInRange(X0)))` | `Threshold(Pyr(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Pyr(X0))` | `Threshold(Pyr(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RelativeDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(RelativeDifference(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RelativeDifference(AbsoluteDifference(X0)))` | `Threshold(RelativeDifference(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(RelativeDifference(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RelativeDifference(BinaryInRange(X0)))` | `Threshold(RelativeDifference(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RelativeDifference(X0))` | `Threshold(RelativeDifference(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RobertCross(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(RobertCross(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RobertCross(AbsoluteDifference(X0)))` | `Threshold(RobertCross(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RobertCross(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(RobertCross(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RobertCross(BinaryInRange(X0)))` | `Threshold(RobertCross(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(RobertCross(X0))` | `Threshold(RobertCross(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sharpen(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Sharpen(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sharpen(AbsoluteDifference(X0)))` | `Threshold(Sharpen(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sharpen(X0))` | `Threshold(Sharpen(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sobel(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Sobel(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sobel(AbsoluteDifference(X0)))` | `Threshold(Sobel(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sobel(BinaryInRange(AbsoluteDifference(X0))))` | `Threshold(Sobel(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sobel(BinaryInRange(X0)))` | `Threshold(Sobel(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sobel(X0))` | `Threshold(Sobel(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Square(AbsoluteDifference(X0)))` | `Threshold(Square(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Square(X0))` | `Threshold(Square(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(SquareRoot(AbsoluteDifference(X0)))` | `Threshold(SquareRoot(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(SquareRoot(X0))` | `Threshold(SquareRoot(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sub(X0, X1))` | `Threshold(Sub(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(Sub(X1, X0))` | `Threshold(Sub(X1, X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(ThresholdOtsu(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(ThresholdOtsu(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(ThresholdOtsu(AbsoluteDifference(X0)))` | `Threshold(ThresholdOtsu(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(ThresholdOtsu(X0))` | `Threshold(ThresholdOtsu(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `ThresholdAt1(X0)` | `Threshold(X0)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseAnd(X1, X0)` | `BitwiseAnd(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `BitwiseXor(X0, X0)` | `InRange(X0)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 192 | 0 | gray-noise-7:same (param-context 0) |
| `BitwiseXor(X1, X0)` | `BitwiseXor(X0, X1)` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `GaborFilter(BitwiseAndMask(X0, X1))` | `GaborFilter(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 3) |
| `GaborFilter(BitwiseAndMask(X1, X0))` | `GaborFilter(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 3) |
| `GaborFilter(BitwiseOr(X0, X1))` | `GaborFilter(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `GaborFilter(Max(X0, X1))` | `GaborFilter(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `GaborFilter(Min(X0, X1))` | `GaborFilter(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 3) |
| `GaborFilter(MorphGradient(X0))` | `GaborFilter(Dilate(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `GaborFilter(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `GaborFilter(DistanceTransformAndThresh(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 9) |
| `MedianBlur(BinaryInRange(BitwiseNot(X0)))` | `MedianBlur(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `MedianBlur(BitwiseAndMask(X0, X1))` | `MedianBlur(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `MedianBlur(BitwiseAndMask(X1, X0))` | `MedianBlur(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 238 | 0 | gray-noise-7:ones (param-context 0) |
| `MedianBlur(BitwiseOr(X0, X1))` | `MedianBlur(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 0 | gray-noise-7:same (param-context 0) |
| `MedianBlur(Dilate(BinaryInRange(X0)))` | `Close(Dilate(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 0) |
| `MedianBlur(Dilate(BitwiseNot(X0)))` | `Close(Dilate(BitwiseNot(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 119 | 0 | gray-noise-7:same (param-context 0) |
| `MedianBlur(Erode(X0))` | `Erode(Erode(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 119 | 0 | gray-noise-7:same (param-context 0) |
| `MedianBlur(Max(X0, X1))` | `MedianBlur(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 126 | 0 | gray-noise-7:same (param-context 0) |
| `MedianBlur(Min(X0, X1))` | `MedianBlur(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 118 | 0 | gray-noise-7:independent (param-context 0) |
| `MedianBlur(RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0))))` | `RemoveSmallHoles(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | binary-checker-16:same (param-context 3) |
| `MedianBlur(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(MedianBlur(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-16:same (param-context 1) |
| `MedianBlur(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(MedianBlur(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `MedianBlur(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | `Close(RemoveSmallObjects(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 0) |
| `MedianBlur(Square(AbsoluteDifference(AbsoluteDifference(X0))))` | `Square(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(Square(AbsoluteDifference(X0)))` | `Square(MedianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(Square(X0))` | `Square(MedianBlur(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(SquareRoot(AbsoluteDifference(AbsoluteDifference(X0))))` | `SquareRoot(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(SquareRoot(AbsoluteDifference(X0)))` | `SquareRoot(MedianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(SquareRoot(X0))` | `SquareRoot(MedianBlur(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(Threshold(AbsoluteDifference(AbsoluteDifference(X0))))` | `Threshold(MedianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(Threshold(AbsoluteDifference(X0)))` | `Threshold(MedianBlur(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `MedianBlur(Threshold(X0))` | `Threshold(MedianBlur(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RelativeDifference(BinaryInRange(BitwiseNot(X0)))` | `RelativeDifference(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(BitwiseAndMask(X0, X1))` | `RelativeDifference(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `RelativeDifference(BitwiseAndMask(X1, X0))` | `RelativeDifference(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:ones (param-context 0) |
| `RelativeDifference(BitwiseOr(X0, X1))` | `RelativeDifference(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 143 | 0 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(Max(X0, X1))` | `RelativeDifference(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 143 | 0 | gray-noise-7:same (param-context 0) |
| `RelativeDifference(Min(X0, X1))` | `RelativeDifference(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 165 | 0 | gray-noise-7:independent (param-context 0) |
| `FillHoles(BinaryInRange(BitwiseNot(X0)))` | `FillHoles(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FillHoles(BitwiseAndMask(X0, X1))` | `FillHoles(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `FillHoles(BitwiseAndMask(X0, X1))` | `FillHoles(BitwiseAnd(X0, X1))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `FillHoles(BitwiseAndMask(X1, X0))` | `FillHoles(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(BitwiseOr(X0, X1))` | `FillHoles(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(Dilate(AbsoluteDifference(X0)))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 1) |
| `FillHoles(DistanceTransformAndThresh(BinaryInRange(X0)))` | `FillHoles(DistanceTransform(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `FillHoles(FluoTopHat(BinaryInRange(X0)))` | `FillHoles(DistanceTransform(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(FluoTopHat(X0))` | `FillHoles(DistanceTransform(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FillHoles(GaussianBlur(AbsoluteDifference(AbsoluteDifference(X0))))` | `FillHoles(Dilate(AbsoluteDifference(AbsoluteDifference(X0))))` | exact-interior | all domains equal outside 2-pixel border; tested parameter contexts | 1280 | 255 | 0 | real:melanoma:0:same (param-context 1) |
| `FillHoles(GaussianBlur(AbsoluteDifference(X0)))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `FillHoles(GaussianBlur(X0))` | `FillHoles(Dilate(X0))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | binary-noise-7:same (param-context 0) |
| `FillHoles(Max(X0, X1))` | `FillHoles(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(Mean(X0, X1))` | `FillHoles(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `FillHoles(Mean(X0, X1))` | `FillHoles(Add(X0, X1))` | exact-interior | all domains equal outside 1-pixel border; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `FillHoles(Min(X0, X1))` | `FillHoles(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(Pyr(AbsoluteDifference(X0)))` | `FillHoles(Close(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `FillHoles(Pyr(BinaryInRange(X0)))` | `Close(Dilate(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `FillHoles(RelativeDifference(AbsoluteDifference(X0)))` | `FillHoles(Log(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `FillHoles(RemoveSmallHoles(AbsoluteDifference(X0)))` | `RemoveSmallHoles(FillHoles(AbsoluteDifference(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(RemoveSmallHoles(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallHoles(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(RemoveSmallHoles(BinaryInRange(X0)))` | `RemoveSmallHoles(FillHoles(BinaryInRange(X0)))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(RemoveSmallHoles(X0))` | `RemoveSmallHoles(FillHoles(X0))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `FillHoles(RemoveSmallObjects(BinaryInRange(AbsoluteDifference(X0))))` | `RemoveSmallObjects(FillHoles(BinaryInRange(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | real:dent:0:same (param-context 1) |
| `BitwiseAndMask(X0, X1)` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:independent (param-context 0) |
| `BitwiseAndMask(X1, X0)` | `BitwiseAnd(X0, X1)` | exact-binary | binary inputs; tested parameter contexts | 1280 | 254 | 0 | gray-noise-7:ones (param-context 0) |
| `RemoveSmallHoles(AbsoluteDifference(BitwiseNot(X0)))` | `RemoveSmallHoles(AbsoluteDifference(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(BinaryInRange(BitwiseNot(X0)))` | `RemoveSmallHoles(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(BitwiseAndMask(X0, X1))` | `RemoveSmallHoles(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `RemoveSmallHoles(BitwiseAndMask(X1, X0))` | `RemoveSmallHoles(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallHoles(BitwiseOr(X0, X1))` | `RemoveSmallHoles(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallHoles(BitwiseXor(X0, X0))` | `RemoveSmallHoles(InRange(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(Close(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 0) |
| `RemoveSmallHoles(Dilate(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 0) |
| `RemoveSmallHoles(DistanceTransformAndThresh(BinaryInRange(X0)))` | `RemoveSmallHoles(DistanceTransform(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallHoles(DistanceTransformAndThresh(BitwiseNot(AbsoluteDifference(X0))))` | `RemoveSmallHoles(DistanceTransform(BitwiseNot(AbsoluteDifference(X0))))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallHoles(FluoTopHat(X0))` | `RemoveSmallHoles(DistanceTransform(X0))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `RemoveSmallHoles(GaussianBlur(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 0) |
| `RemoveSmallHoles(Max(X0, X1))` | `RemoveSmallHoles(Add(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallHoles(Mean(X0, X1))` | `RemoveSmallHoles(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `RemoveSmallHoles(Mean(X0, X1))` | `RemoveSmallHoles(Add(X0, X1))` | exact-interior | all domains equal outside 3-pixel border; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:zero (param-context 0) |
| `RemoveSmallHoles(Min(X0, X1))` | `RemoveSmallHoles(BitwiseAndMask(X0, X1))` | exact-all | all tested binary/grayscale/real uint8 inputs; parameter contexts | 1280 | 0 | 0 | — |
| `RemoveSmallHoles(MorphGradient(BinaryInRange(X0)))` | `RemoveSmallHoles(Laplacian(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-gradient-16:same (param-context 1) |
| `RemoveSmallHoles(Pyr(AbsoluteDifference(X0)))` | `RemoveSmallHoles(AbsoluteDifference(AbsoluteDifference(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-thin-line-16:same (param-context 0) |
| `Sobel(BinaryInRange(BitwiseNot(X0)))` | `Sobel(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Sobel(BitwiseAndMask(X0, X1))` | `Sobel(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |
| `Sobel(BitwiseAndMask(X1, X0))` | `Sobel(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:ones (param-context 0) |
| `Sobel(BitwiseNot(BinaryInRange(X0)))` | `Sobel(BinaryInRange(BinaryInRange(X0)))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 3) |
| `Sobel(BitwiseOr(X0, X1))` | `Sobel(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Sobel(Max(X0, X1))` | `Sobel(Add(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:same (param-context 0) |
| `Sobel(Min(X0, X1))` | `Sobel(BitwiseAnd(X0, X1))` | exact-binary | binary inputs; tested parameter contexts | 1280 | 255 | 0 | gray-noise-7:independent (param-context 0) |

## Negative results / near misses

| Hypothesis | Result | Counterexample |
|---|---|---|
| `MedianBlur(MedianBlur(x)) = MedianBlur(x)` | refuted | binary-noise-7, params=[23, 128, 0, 0, 0, 0, 0, 0], max_abs_diff=255 |
| `GaussianBlur(GaussianBlur(x)) = GaussianBlur(x)` | refuted | binary-noise-7, params=[23, 128, 0, 0, 0, 0, 0, 0], max_abs_diff=25 |
| `Dilate(Dilate(x)) = Dilate(x)` | refuted | binary-single-pixel-7, params=[23, 128, 0, 0, 0, 0, 0, 0], max_abs_diff=255 |
| `Threshold(GaussianBlur(x)) = GaussianBlur(Threshold(x))` | refuted | binary-noise-7, params=[0, 128, 0, 0, 0, 0, 0, 0], max_abs_diff=128 |

## Scope limits

- Search covers unary chains and unary wrappers around size-1 binary roots with equal-variable/constant-image operands. It does not enumerate arbitrary nested binary trees.
- The configured per-size candidate cap is reported above; rows from a truncated level are not an exhaustive grammar result.
- Many observed groups are degenerate output coincidences (including constant-zero signatures) and are discovery evidence only, not rules to install without broader validation.
- Parameter composition/generalization is not attempted: the requested parameter-aware rule extension was declined, and evaluator parameters are not attached to operator nodes.
- `exact-all` means equality on all listed grayscale/binary/real cases and the sampled parameter contexts; it is not a proof over all uint8 images or parameter values.
