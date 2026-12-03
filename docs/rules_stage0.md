# Rewrite-rule work — Stage 0 code inventory

Read-only inspection of `expr.py`, `evaluate.py`, `db.py`, `egraph.py`,
`ceggp.py`, `readimage.py`, `run_ceggp.sh`, dataset manifests, and `test.py`.
No source or evaluator semantics were changed during Stage 0. This document's
sections A–E record the Stage 0 baseline; later integration changes are noted
at the end.

## Project facts

- **Image type:** `_read_inputs` returns six separate 2-D `uint8` channels:
  resized B, G, R, H, S, V. Operators usually receive one grayscale channel,
  not a multichannel image. Several operations specifically require binary-like
  input. ROI masks can contain labels other than 0/255.
- **Fitness:** `compute_iou`, an IoU-style metric. It binarizes positive
  predictions in place; when the target sum is zero it complements target and
  prediction before calculating logical intersection/union.
- **Dataset location:** `datasets/<dataset-name>/dataset.csv` and its referenced
  images/masks. Available manifests include `dent`, `dent_Conjonctif`,
  `dent_Dent`, `dent_Desmodonte`, `dent_Epithelium`, `dent_os`, and `melanoma`.
- **Parameters:** the expression nodes do not contain operator parameters.
  `ceggp.py` samples a separate flat integer list in `[0,254]`.

## A. Grammar

`Expr` has 49 variants: `Var` (one leaf), 38 unary operators, and 10 binary
operators. All parameter values below are external to the AST, not evolved
children. “Count” is `number_of_consts()` in `expr.py`.

| Variant | Arity | Typical input → output | External parameters / domain used by evaluator |
|---|---:|---|---|
| `Var(idx)` | 0 | Dataset channel → same array | `idx` is an AST integer; CGP uses 0–5 |
| `Add(left,right)` | 2 | uint8 images → uint8 | None |
| `Sub(left,right)` | 2 | uint8 images → uint8 | None |
| `Exp(child)` | 1 | uint8 → uint8 | None |
| `Log(child)` | 1 | uint8 → uint8 | None |
| `Erode(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `Dilate(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `Open(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `Close(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `MorphGradient(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `MorphTopHat(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `MorphBlackHat(child)` | 1 | image → same dtype | Count 2: size code, shape code |
| `FillHoles(child)` | 1 | 2-D or 3-channel image → image | None |
| `RemoveSmallHoles(child)` | 1 | binary-like → uint8 0/255 | Count 1: hole area threshold |
| `RemoveSmallObjects(child)` | 1 | binary-like → uint8 0/255 | Count 1: object minimum size |
| `MedianBlur(child)` | 1 | image → uint8 | Count 1: kernel code |
| `GaussianBlur(child)` | 1 | image → same dtype | Count 1: kernel code |
| `Laplacian(child)` | 1 | image → uint8 | None |
| `Sobel(child)` | 1 | image → uint8 | Count 2: kernel code, x/y selector |
| `RobertCross(child)` | 1 | image → uint8 | None |
| `Canny(child)` | 1 | uint8 → binary uint8 | Count 2: low/high thresholds |
| `Sharpen(child)` | 1 | image → same dtype | None |
| `Kirsch(child)` | 1 | image → uint8 | None |
| `Embossing(child)` | 1 | image → uint8 | None |
| `Pyr(child)` | 1 | 2-D image → resized-back image | Count 1: down/up selector |
| `Denoizing(child)` | 1 | uint8 → uint8 | Count 1: NLM strength `h` |
| `AbsoluteDifference(child)` | 1 | image → uint8-like residual | Count 2: blur kernel code, offset |
| `AbsoluteDifference2(left,right)` | 2 | images → uint8 | None |
| `RelativeDifference(child)` | 1 | image → uint8 | Count 1: blur kernel code |
| `FluoTopHat(child)` | 1 | image → rescaled uint8 | Count 2: size code, shape code |
| `GaborFilter(child)` | 1 | image → same dtype | Count 2: encoded Gabor values |
| `DistanceTransform(child)` | 1 | binary-like uint8 → uint8 | None |
| `DistanceTransformAndThresh(child)` | 1 | binary-like → binary uint8 | Count 1: threshold |
| `Threshold(child)` | 1 | image → uint8 | Count 2: mode selector, threshold |
| `ThresholdAt1(child)` | 1 | image → uint8 | Count 2: mode selector, threshold |
| `BinaryInRange(child)` | 1 | image → binary uint8 | Count 2: range endpoints |
| `InRange(child)` | 1 | image → masked image | Count 2: range endpoints |
| `BitwiseAnd(left,right)` | 2 | images → uint8 | None |
| `BitwiseAndMask(left,right)` | 2 | image + mask → image | None |
| `BitwiseNot(child)` | 1 | image → same dtype | None |
| `BitwiseOr(left,right)` | 2 | images → uint8 | None |
| `BitwiseXor(left,right)` | 2 | images → uint8 | None |
| `SquareRoot(child)` | 1 | uint8 → uint8 | None |
| `Square(child)` | 1 | uint8 → uint8 | None |
| `Min(left,right)` | 2 | images → elementwise minimum | None |
| `Max(left,right)` | 2 | images → elementwise maximum | None |
| `Mean(left,right)` | 2 | images → uint8 | None |
| `ThresholdOtsu(child)` | 1 | uint8 → uint8 | None |
| `ContourArea(child)` | 1 | contour image → binary uint8 | Count 1: area cutoff/direction |

`Bin` and `Uni` are declared dataclasses but are not in `Expr` and are not
handled by the traversal helpers. There are no constant-image or scalar
terminals in this grammar. `Var.idx` is the only terminal payload.

Parameter mapping:

- The effective (later) `kernel_from_parameters` maps `p[1]` to ellipse for
  `<128`, cross for `128..191`, rectangle for `>=192`; `p[0]` selects size.
  `correct_ksize(p)` computes `round(p*28/255+3)`, clamps to 3–31, then bumps
  even values to the next odd number. For CGP's 0–254 range the result is an
  odd square size from 3 to 31.
- Median/Gaussian/Sobel/residual kernel codes use `correct_ksize`. Sobel's
  second parameter selects x below 128, otherwise y. Threshold selectors
  choose binary below 128 and TOZERO otherwise; their second parameter is the
  threshold. `Pyr` selects down below 128, otherwise up.
- Canny uses its two parameters directly as thresholds. Range functions sort
  their two endpoints. `Denoizing` casts its parameter to `uint8`. `GaborFilter`
  treats its two values as packed 8-bit indices into sigma/theta and
  wavelength/gamma tables; filter size is fixed to 11.
- `AbsoluteDifference` uses the second value as a NumPy offset;
  `ContourArea` uses one value both to choose direction and derive a cutoff.
  Values outside the CGP range are not generally validated.

**Parameter-flow hazard:** most cases in `evaluate_egraph` take a prefix of
the list for the current operator but recurse with the original list, so
nested parameterized operators reuse leading values. `ContourArea` alone
slices the list before recursion. This differs from `ceggp.py`'s recursive
parameter counting and makes parameterized rewrites especially unsafe.

## B. Semantics and identity hazards

Unless specified, images in this pipeline are 2-D `uint8`. OpenCV calls that
omit border arguments use library defaults. Filter calls use default anchor
`(-1,-1)` (centered; for even kernels this has asymmetric placement) and
`BORDER_DEFAULT`/`BORDER_REFLECT_101`. Morphology calls use centered anchor,
`BORDER_CONSTANT`, and OpenCV's morphology default extreme border value.

| Grammar function(s) | Exact implementation in `evaluate.py` | Details that matter for equivalence |
|---|---|---|
| `Add` | `cv2.add(a,b)` | `uint8` saturating addition, not unbounded integer addition |
| `Sub` | `cv2.subtract(a,b)` | Saturates at zero for `uint8` |
| `Mean` | `cv2.addWeighted(a,.5,b,.5,0)` | OpenCV rounding/saturation; not associative |
| `Min`, `Max` | `cv2.min`, `cv2.max` | Elementwise; compatible shapes/types required |
| `BitwiseAnd` | Cast both arrays to `uint8`; `cv2.bitwise_and` | Bitwise, not Boolean logic on arbitrary grayscale values |
| `BitwiseAndMask` | Cast arrays; `cv2.bitwise_and(x,x,mask=y)` | `y` is a nonzero selection mask, not the second bitwise operand |
| `BitwiseOr`, `BitwiseXor`, `BitwiseNot` | `cv2.bitwise_or/xor/not` | Bitwise semantics; for uint8, NOT maps `x` to `255-x` |
| `AbsoluteDifference2` | `255 - cv2.absdiff(a,b)` | Inverse absolute difference, not absolute difference |
| `Exp` | `cv2.exp((a/255).astype(float32))*255`, then `.astype(uint8)` | No explicit clipping before cast |
| `Log` | `np.log1p(a).astype(uint8)` | Truncating cast; compresses values, no rescaling |
| `SquareRoot`, `Square` | OpenCV `sqrt` / `pow` on `a/255` float32, rescale by 255, cast uint8 | NumPy cast truncates; do not assume ideal real arithmetic |
| `MedianBlur` | Cast uint8; `cv2.medianBlur(x,correct_ksize(p))` | Odd kernels; OpenCV uses replicated borders; not generally idempotent |
| `GaussianBlur` | `cv2.GaussianBlur(a,(k,k),0)` | Sigma inferred; `BORDER_DEFAULT`; OpenCV output-depth rounding |
| `Laplacian` | `cv2.Laplacian(a,CV_64F).astype(uint8)` | Default kernel/border; signed response cast without clipping |
| `Sobel` | `cv2.Sobel(a,CV_64F,1,0 or 0,1,ksize=k).astype(uint8)` | Default border; signed derivative cast directly, not magnitude |
| `RobertCross` | Normalize to float32 `[0,1]`; two `filter2D` calls with fixed 2×2 kernels; sqrt squared responses; scale/cast uint8 | Even 2×2 kernels and default anchor/border |
| `Canny` | Cast uint8; `cv2.Canny(x,t0,t1)` | OpenCV defaults, including `L2gradient=False`; output 0/255 |
| `Sharpen` | `cv2.filter2D(a,-1,[[0,-1,0],[-1,5,-1],[0,-1,0]])` | Default anchor/border; output same depth with OpenCV saturation |
| `GaborFilter` | Fixed 11×11 `cv2.getGaborKernel`; `cv2.filter2D(a,-1,kernel)` | Default filter anchor/border; effective Gabor helper is the later packed-index version |
| `Kirsch` | Eight `filter2D(...,CV_32F,kernel/5)` responses; pixelwise max; clip above 255; cast uint8 | Negative results are not clipped before cast |
| `Embossing` | `filter2D(x,CV_32F,KERNEL_EMBOSS)`; clip above 255; cast uint8 | Negative results are not clipped before cast |
| `Erode`, `Dilate` | `cv2.erode/dilate` with effective generated square kernel | Default morphology border/anchor; one iteration |
| `Open`, `Close` | `cv2.morphologyEx` with `MORPH_OPEN/CLOSE` | OpenCV's erosion/dilation sequence and morphology defaults |
| `MorphGradient` | `cv2.morphologyEx(...,MORPH_GRADIENT,kernel)` | Dilation minus erosion in image dtype |
| `MorphTopHat`, `MorphBlackHat` | `cv2.morphologyEx(...,MORPH_TOPHAT/BLACKHAT,kernel)` | Input-open / close-input, with OpenCV dtype and border behavior |
| `FluoTopHat` | Top-hat morphology with `iterations=10`; kurtosis/skew-dependent percentile clipping (15–99.5 or 15–100), rescale, cast uint8 | Global-statistics transform; not the ordinary top-hat operator |
| `FillHoles` | `findContours(RETR_EXTERNAL,CHAIN_APPROX_SIMPLE)`; fill all external contours with 255 via `drawContours` | Supports 2-D or 3-channel arrays; behavior depends on contour interpretation |
| `RemoveSmallObjects` | `skimage.morphology.remove_small_objects(a>0,min_size=p)`; multiply by 255 and cast uint8 | First binarizes any nonzero value; connectivity default applies |
| `RemoveSmallHoles` | `skimage.morphology.remove_small_holes(a>0,area_threshold=p)`; multiply by 255 and cast uint8 | First binarizes; connectivity default applies |
| `Threshold`, `ThresholdAt1` | Same code: `cv2.threshold`; selector `<128` chooses `THRESH_BINARY`, otherwise `THRESH_TOZERO` | Strict `src > threshold`; these operators are implementation-identical |
| `ThresholdOtsu` | Cast uint8; `cv2.threshold(x,0,255,THRESH_TOZERO+THRESH_OTSU)` | Otsu-selected threshold, but TOZERO output rather than binary |
| `BinaryInRange` | Sort endpoints; `cv2.inRange(a,lo,hi)` | Inclusive bounds; output 0/255 |
| `InRange` | `cv2.bitwise_and(a,a,mask=cv2.inRange(...))` | Keeps original values in range, zero elsewhere |
| `DistanceTransform` | Cast uint8; `cv2.distanceTransform(x,DIST_L2,3)` then `cv2.normalize(...,0,255,NORM_MINMAX,CV_8U)` | Binary convention and per-image normalization matter |
| `DistanceTransformAndThresh` | Same transform/normalization, then `cv2.threshold(...,p,255,THRESH_BINARY)` | Strict threshold of normalized uint8 values |
| `Pyr` | `pyrDown` or `pyrUp`, then `resize` back to original width/height | Assumes 2-D shape; OpenCV default interpolation/rounding |
| `Denoizing` | Cast uint8; `cv2.fastNlMeansDenoising(x,None,h=np.uint8(p))` | OpenCV defaults for windows; quantized strength |
| `AbsoluteDifference` | `image - cv2.GaussianBlur(image,(k,k),0) + offset` | NumPy uint8 arithmetic may wrap; it is not `absdiff` |
| `RelativeDifference` | Gaussian blur; float32 division by `blur+1e-15`; `cv2.normalize(img,img,max,min,NORM_MINMAX)`; cast uint8 | Global/reversed-range normalization; constant and near-zero cases matter |
| `ContourArea` | `findContours(RETR_LIST,CHAIN_APPROX_SIMPLE)`; select area `>=p-128` if `p>128`, otherwise `<=128-p`; fill and binary-threshold | 2-D/3-channel fill helper; output binary |

The earlier `kernel_from_parameters(const_params)` and
`gabor_kernel(ksize,theta,sigma)` definitions are shadowed by later definitions
of the same names. The effective morphology helper uses `p[1]` for shape and
`p[0]` for size; the effective Gabor helper decodes packed parameter bits.
Neither morphology nor filtering calls explicitly sets a custom anchor.

Other `evaluate.py` helpers not used by any current `Expr` variant:

- `f_contour_contrast`, `f_contour_dissimilarity`, `f_contour_homogeneity`,
  `f_contour_ASM`, `f_contour_energy`, and `f_contour_correlation`: OpenCV
  contours plus `skimage.feature.graycomatrix/graycoprops`, then parameter
  comparisons and filled binary contours.
- `f_local_binary_pattern`: `skimage.feature.local_binary_pattern`.
- `f_normalization`: `cv2.normalize(...,0,255,NORM_MINMAX)`.
- Kernel builders call `cv2.getStructuringElement` for ellipse/cross/rect;
  `correct_ksize` remaps, clamps and makes the size odd. These helpers are
  reachable only through the operators noted above or direct callers.

## C. Rule format, matching, and constants

- `Pattern(source,target)` stores two expression patterns. Strings are
  pattern variables matching arbitrary e-classes/subtrees. Repeated strings
  bind to the same e-class. Operators in a pattern are concrete dataclass
  types; fixed `Var(idx)` can match a specific terminal.
- `DataBase` indexes e-nodes by operator skeleton and child e-class IDs.
  `compileToQuery` turns a source into atoms; `genericJoin` and trie
  intersections enumerate substitutions. `reprPat` substitutes bindings in
  the target; `applyMatch` adds the target and merges its e-class with the
  matched source class.
- Application is source-directed: only `source` is matched. Merging makes
  the two trees equivalent in the e-graph, but does not automatically match
  the reverse direction; add a reverse pattern if it must be applied too.
- There are no constant-image AST nodes, and external operator parameters
  are absent from e-nodes. `EGraph.add(...,consts=[])` stores `consts` in
  `EClass.eclass_data`, but constant analysis/folding is TODO and not used.
- `Pattern.properties` exists but constraints are TODO; `isValidConditions`
  always returns `True`. There are no parameter wildcards, arithmetic,
  value/type analysis, or binary-image guards.
- `runEqSat` caps work at 30 iterations and rebuilds after matches. Its
  `scheduler` argument is not used to configure scheduling, and the current
  `rule_sched` condition does not implement the intended five-round ban.
  There are no node/e-class size limits.

**Worked example from `db.py`'s Pattern documentation:**
`Pattern(Add("x","y"),Add("y","x"))` matches an `Add` e-node, binds its left
and right child classes to `x` and `y`, builds the reversed `Add` through
`reprPat`, then merges the two root classes. This is an illustrative pattern;
there is no active image rule list in `ceggp.py`.

`test.py` also contains a distributivity pattern using `Mul` and `Const`, but
those types do not exist in this checkout's `Expr`, so that demo is stale and
not runnable as written.

## D. Format limitations and proposed minimal extension

| Capability | Current support |
|---|---|
| Parameter arithmetic such as `k1+k2-1` | No: parameters are not in e-nodes or match substitutions |
| Guards such as `k1<=k2` or “x is binary” | No: conditions and image-domain analysis are stubs |
| RHS shorter than LHS | Yes structurally: e.g. `Pattern(BitwiseNot(BitwiseNot("x")),"x")`; parameterized rewrites still have unsafe external-parameter association |

**Smallest safe proposal (not implemented):** add a separate parameter-aware
rule descriptor that binds the parameter blocks to matched operator
occurrences, allows an RHS parameter-expression builder, and accepts a guard
callback over subtree and parameter bindings. A binary-only rule also needs
an explicit domain declaration or supplied analysis context; the current
expression does not establish that an image is binary. Keep existing
`Pattern` and evaluator semantics unchanged. Parameter-free structural rules
can be explored without this extension. Waiting for approval before extending
the format.

## E. Integration and execution

- `ceggp.py` creates an `EGraph`, inserts channel variables and CGP nodes,
  uses `hashcon` for novelty checks, and propagates mutated nodes through
  dependent columns. It imports no `db.py`, defines no `Pattern` set, and
  never calls `runEqSat`/`eqSat`. In current CGP runs the e-graph is used for
  hash-consing/storage, not rewrite saturation.
- `evaluate_egraph` chooses an enode from an e-class and recursively evaluates
  it. Its e-class cache lookup is commented out; `useCache` does not activate
  memoization.
- `cache_fitness` and `cache_params` are lists of per-output dictionaries
  keyed by root e-class ID. Scores are computed for training images and
  cached unless `recalc` is true. `count` increments once per `calc_score`
  batch if any root required evaluation, not once per image-level evaluation.
  The update branch also references undefined `cache[ix][root]`.
- `run_ceggp.sh START END DATASET` creates `results/DATASET`, loops over the
  two numeric bounds, and runs `python ceggp.py DATASET`, appending output and
  timing. The loop index is not passed to Python (no per-run seed). Its
  `/usr/bin/time -f` option is GNU-style and may not work with macOS time.
- `ceggp.py` reads `datasets/<dataset>/dataset.csv`; training/testing rows
  feed `_read_inputs` and `_read_mask`. It selects columns containing
  `"Label"` with that capitalization. `_read_inputs` resizes by 0.1 and
  returns BGR then HSV channels as separate arrays. `_read_mask` accepts ROI,
  ZIP, or PNG, scales by 0.1, and returns uint8.
- The default call is `test_evo(100,0.3,0.6,5000,40000)` using the dataset in
  `sys.argv[1]`. `sys.argv[2] == "optuna"` selects an Optuna branch.

## Decisions received before Stage 1

1. Target domain: grayscale `uint8`; binary inputs remain a separate
   diagnostic domain.
2. Use all seven dataset manifests under `datasets/`, with a deterministic
   sample from each.
3. No canonical environment was specified. The runs used the available
   `pycgp3.11` environment because the default interpreter lacks `mahotas`.
4. The parameter-aware format extension was declined. No parameter arithmetic
   or domain guards are added.

## Stage 0 checkpoint

This was the requested read-only inventory before Stage 1. Later stages are
tracked in `docs/rules_summary.md`; evaluator and grammar semantics remain
unchanged.

## Post-Stage-0 integration note

The later implementation adds `EXACT_RULES` saturation at each CGP output
before fitness evaluation, extracts the lowest-cost representative, and
caches fitness by canonical expression with one shared sampled parameter
vector per output/equivalence class. `ceggp.py` now accepts
`DATASET [optuna] --rules {none,exact,exact+approx} --seed N` plus population
limits. `run_ceggp.sh START END DATASET [RULES]` defaults to `exact`, passes
the loop index as the seed, and writes under `results_test/DATASET`; it uses
GNU `gtime -f` when installed and macOS `/usr/bin/time` otherwise.
