# Stage 2 — theoretical candidates checked against `evaluate.py`

These are finite observational probes using `evaluate_egraph`, not proofs.
Inputs included deterministic random binary and grayscale images (7×7, 16×16,
31×31), constants, a gradient, checkerboard, thin line, and single-variable
or independently generated second images. Parameterized probes used seven
prefixes including kernel codes 0, 5, 23, 41, 128, 192, 254 and shape/mode
selectors spanning the effective evaluator branches. Real images are covered
in the separate Stage 1 search, not in this initial theoretical probe.

The project owner selected grayscale inputs and declined a parameter-aware
rule format. Therefore binary-only identities are not general rules for the
selected input domain, and per-node parameter-composition formulas are not
representable as rules in the current AST.

## Confirmed on the probe suite

| Candidate | Result | Probe count / scope |
|---|---|---|
| `BitwiseNot(BitwiseNot(x)) = x` | Exact | 15 grayscale/binary images |
| `Max(x,x) = Min(x,x) = Mean(x,x) = x` | Exact | 15 images each |
| `BitwiseAnd/BitwiseOr(x,x) = x` | Exact | 15 images each |
| `ThresholdAt1(x) = Threshold(x)` | Exact; both dispatch to the same code | 105 tests over parameter prefixes |
| `Threshold(Threshold(x)) = Threshold(x)` | Exact for the evaluator's shared external parameter context | 105 tests |
| `Open(Open(x)) = Open(x)`; `Close(Close(x)) = Close(x)` | Exact | 105 tests each over morphology parameters |
| `FillHoles(FillHoles(x)) = FillHoles(x)` | Exact | 15 images |
| Repeating `RemoveSmallObjects` / `RemoveSmallHoles` with the same threshold | Exact | 15 images each |
| `Dilate(Erode(x)) = Open(x)`; `Erode(Dilate(x)) = Close(x)` | Exact | 105 tests each over morphology parameters |
| `Sub(Dilate(x),Erode(x)) = MorphGradient(x)` | Exact | 105 tests |
| `Sub(x,Open(x)) = MorphTopHat(x)`; `Sub(Close(x),x) = MorphBlackHat(x)` | Exact | 105 tests each |
| Erode/dilate duality under `BitwiseNot`; open/close duality under complement | Exact | 105 tests per identity |
| `MorphBlackHat(BitwiseNot(x)) = MorphTopHat(x)` | Exact | 105 tests |
| `MorphGradient(BitwiseNot(x)) = MorphGradient(x)` | Exact | 105 tests |
| De Morgan for bitwise NOT with `Min/Max` and bitwise `And/Or` | Exact for uint8 | 60 two-input tests per identity |
| Lattice absorptions `Min(x,Max(x,y))=x`, `Max(x,Min(x,y))=x` | Exact | 60 two-input tests each |
| Bitwise absorptions `And(x,Or(x,y))=x`, `Or(x,And(x,y))=x` | Exact | 60 two-input tests each |
| Dilation distributes over `Max`; erosion distributes over `Min` | Exact | 420 tests each over grayscale/binary pairs and morphology parameters |
| Saturating `Add`, bitwise `Xor`/`And`/`Or`, and `Min`/`Max` associativity | Exact in tested uint8 cases | 30 random three-input tests per check |
| `Sub(x,x) = BitwiseXor(x,x)` | Exact zero-output identity | 60 two-input tests |
| `Canny(BitwiseNot(x)) = Canny(x)` | Exact | 60 tests over four threshold pairs |
| `Add(x,Sub(y,y))=x`, `Sub(x,Sub(y,y))=x`, `Min(x,Sub(y,y))=Sub(y,y)`, and bitwise zero/ones identities | Exact on uint8 | 9 random grayscale operand pairs each; `Sub(y,y)` supplies zero and its complement supplies 255 |
| `Threshold(Max(x,y))=Max(Threshold(x),Threshold(y))`; `Square(Max(x,y))=Max(Square(x),Square(y))` | Exact in tested cases | 9 random grayscale operand pairs; threshold used three mode/threshold settings |

These results support candidate normalization rules, but Stage 4 still needs
random-subtree tests and full saturation checks before inclusion in
`EXACT_RULES`.

Some identities above were tested with ordinary variable leaves but are not
installed as generic patterns. For example, `Max(x,x)=x`, the
`MorphGradient = Sub(Dilate,Erode)` expansion, and top-hat subtraction
identities evaluate a matched subtree a different number of times on the two
sides. A subtree containing `ContourArea` consumes the external parameter
list, so duplicating or deleting that evaluation can change a later sibling's
parameters. The current matcher cannot guard against such a subtree; those
rules are excluded despite passing the simple-array probes.

## Refuted or domain-limited

| Candidate | Result | Counterexample / reason |
|---|---|---|
| `Sub(Sub(x,y),x) = Sub(x,Sub(y,x))` | Refuted | Grayscale 7×7 random input; first max absolute difference 251, maximum observed 255. `cv2.subtract` saturates at zero. |
| `Mean` associativity | Refuted | Three independent grayscale inputs; 7×7 example differs by 44 (maximum observed 64) due `cv2.addWeighted` rounding. |
| Textbook `absdiff(x,x)=0` applied to `AbsoluteDifference2` | Refuted | `f_absolute_difference2` is `255-cv2.absdiff`; equal operands produce an all-255 image, not zero. |
| `Erode(Erode(x)) = Erode(x)` with the same effective kernel | Refuted | Random grayscale 7×7 input differs by up to 133. Independent kernel composition cannot be encoded in this AST. |
| Same-parameter threshold/invert commutation without threshold flip | Refuted | Random grayscale 16×16 input differs by 255. The required limiter/threshold adjustment is not expressible in current rules. |
| `Max(x,y) = BitwiseOr(x,y)` | Refuted for grayscale; holds on binary values in the tested cases | Independent grayscale operands differ (max difference 124). |
| `Min(x,y) = BitwiseAnd(x,y)` | Refuted for grayscale; holds on binary values in the tested cases | Independent grayscale operands differ (max difference 126). |
| `BitwiseAndMask(x,y) = BitwiseAnd(x,y)` | Refuted for grayscale; binary-mask domain only | An arbitrary grayscale mask is a nonzero selector in OpenCV, not a bitwise operand; max difference 254. |
| `Square(x)=x`, `SquareRoot(x)=x` | Binary-only observations, not grayscale rules | Grayscale 7×7 examples differ (64 and 63 respectively). |
| `Open(Erode(x)) = Erode(Open(x))` | Refuted | 7×7 random grayscale example; maximum observed difference 255. |
| Repeated median blur, repeated Gaussian blur, repeated dilation | Refuted | All have concrete 7×7 counterexamples; see `reports/equivalences.md`. |

## Not representable or not a grammar operation

- Erosion/dilation composition with independently chosen `k1,k2`, Gaussian
  sigma composition, and chained thresholds with independently chosen
  thresholds cannot be stated in the current rule format: the parameters are
  external to nodes, and nested parameterized operators reuse prefixes.
- The kernel-size parameter is remapped to odd sizes 3–31; size 1 and even
  structuring elements are not reachable through the active morphology
  evaluator. Testing such values as though they were current grammar
  parameters would not test project semantics.
- Box blur is not an `Expr` variant.
- Invert/threshold identities requiring a flipped threshold need parameter
  arithmetic and a guard; those are not available, and no such rule is added.

## Negative rules

Stage 1 records concrete failures for median/Gaussian composition, repeated
dilation, and threshold/blur reordering. No approximate rule is enabled.
