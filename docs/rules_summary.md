# Image rewrite rules: findings and usage

## What was implemented

- `find_equivalences.py` deterministically builds separate binary and grayscale
  uint8 signature suites, samples one real image from each of the seven dataset
  manifests, enumerates unary compositions and constrained binary roots, and
  writes `reports/equivalences.{md,csv}`.
- `rules_image.py` defines categorized, one-way structural rules.
  `EXACT_RULES` contains only exact candidates; `BINARY_ONLY_RULES` and
  `APPROX_RULES` are empty because the current e-graph has no safe image-domain
  guard and no approximate rule was accepted.
- `tests/test_image_rules.py` checks rules on random subtrees, legal parameter
  values beyond the discovery grid, small and real images, the matcher, and
  saturation outputs.
- `compare_rules.py` compares `none`, `exact`, and `exact+approx` modes on
  reproducible CGP-grammar candidate batches. It writes CSV summaries and
  fitness plots under `reports/rule_benchmark/`.

No changes were made to `expr.py` or `evaluate.py`.

## Empirical highlights

Stage 1 findings and the truncated enumeration counts are in
`reports/equivalences.md`; negative examples are in its “Negative results”
section. The theoretical probes and counterexamples are in
`reports/theoretical_checks.md`.

The final search used 20 inputs (6 binary, 7 synthetic grayscale, 7 real
grayscale—one from each manifest) and 16 sampled parameter contexts. It
recorded 2,175 observed pairs: 1,159 exact-all, 977 binary-only, 39
interior-only, and no approximate pairs. Sizes 1–2 completed (68 and 1,976
candidates); sizes 3–4 hit the 3,000-candidate cap and are explicitly marked
truncated. Many groups are degenerate output coincidences, so only a small
subset was carried into the tested rule module.

The strongest exact normalizations observed include:

- `BitwiseNot(BitwiseNot(x)) -> x`
- `ThresholdAt1(x) -> Threshold(x)` and repeated same-context threshold
- same-parameter `Open`/`Close` idempotence
- `Dilate(Erode(x)) -> Open(x)` and `Erode(Dilate(x)) -> Close(x)`
- uint8 complement dualities for morphology and bitwise De Morgan laws
- binary-mask wrappers such as `Threshold(BinaryInRange(x)) -> BinaryInRange(x)`

Subtraction associativity, median/Gaussian/dilation composition, and several
grayscale lattice shortcuts fail. `AbsoluteDifference2` is implemented as
`255 - cv2.absdiff`, so it is not textbook absolute difference.

## Current rule set

`rules_image.py` exposes 27 entries in `EXACT_RULES`, plus
`BINARY_ONLY_RULES`, `APPROX_RULES`, and `RULE_CATEGORIES`. The active exact rules are one-way
normalizations; commutativity and associativity rewrites are intentionally
omitted to avoid e-graph growth. Parameter-composition rules are empty.

The matcher/e-graph required narrow correctness fixes discovered by the
saturation tests: trie insertion's terminal case, rule matching's nested-root
binding, parent worklist tuple order, stale-class merging, and canonical child
IDs during extraction. The tests now verify saturation and evaluate root
e-class alternatives.

## Parameter and domain limitations

Operator parameters are external to expression nodes. `evaluate_egraph`
normally reuses the same parameter prefix in nested operators; `ContourArea`
is a special case that slices the list. There is no node-level parameter
binding, parameter arithmetic, or binary-value analysis.

The owner declined a parameter-aware rule-format extension. Accordingly:

- no `k1+k2-1`, sigma-composition, or independently parameterized threshold
  rules are installed;
- rules that duplicate or reorder arbitrary subtrees are excluded because a
  subtree containing `ContourArea` can consume parameters and change later
  evaluation contexts;
- `BINARY_ONLY_RULES` remains empty: binary source images do not guarantee
  binary intermediate values, and the matcher cannot guard the matched
  subtree's value domain.

The discovery interpreter mirrors `evaluate_egraph`'s current parameter
passing and is cross-checked against it by pytest.

## Running

Use the installed environment containing the evaluator dependencies:

```bash
/usr/local/anaconda3/envs/pycgp3.11/bin/python find_equivalences.py
/usr/local/anaconda3/envs/pycgp3.11/bin/python -m pytest -q tests/test_image_rules.py
/usr/local/anaconda3/envs/pycgp3.11/bin/python compare_rules.py
```

`find_equivalences.py --datasets ...` selects manifests; `--max-size` and
`--max-candidates-per-size` bound enumeration and are recorded in the report.
`ceggp.py DATASET --rules exact --seed 1` runs the live CGP search with
saturation enabled; `--rules none` disables it. The batch runner accepts
`START END DATASET [RULES]`, for example `bash run_ceggp.sh 1 10 dent exact`.
`compare_rules.py --modes none exact exact+approx --seeds 10` controls the
separate candidate-batch benchmark. Approximate mode currently equals exact
mode because `APPROX_RULES` is empty.

## Benchmark interpretation

`reports/rule_benchmark/benchmark_summary.md` records quality, cache hits,
saturation time, e-graph growth, paired tests/effect sizes, equal-wall-clock
results, and links to the plots.

For the recorded 10-seed `dent` run (3 generations × 4 candidates, 15 nodes,
two training images), equal-candidate results were identical across modes:
best IoU `0.0344 ± 0.0061`; all paired scores tied (Wilcoxon `p=1`). Exact
mode used an average 0.016 s/seed for saturation and verified every rewritten
phenotype. It avoided 2 image evaluations, the same count as the no-rule cache.
At a one-second per-seed wall budget, `none` sampled 65.8 candidates on average
versus 26.2 for `exact`; mean best IoU was 0.0428 versus 0.0392 (paired
Wilcoxon `p=0.03125`, rank-biserial effect `-1`). Thus the measured tradeoff
was saturation overhead, not a quality change at equal candidates. Mean
e-graph size was about 20.9 e-nodes before and 21.2 after saturation; only a
few candidate patterns matched in this small sample. The corresponding
per-rule counts and `exact+approx` results are in the benchmark CSV/Markdown.
`exact+approx` was identical to `exact` because there are no approximate
rules; at equal wall time it sampled 24.8 candidates/seed and averaged 0.0376
best IoU (paired Wilcoxon `p=0.015625`, effect `-1`). The cache avoided two
image-level evaluations in all modes in this run.

The live integration was smoke-tested with
`ceggp.py dent --rules exact --seed 1 --nodes 5 --evals 6 --max-iter 1`:
it saturated three distinct roots and completed training/test evaluation.
That tiny run validates wiring only, not segmentation quality.

This is a fixed random CGP-grammar candidate-batch benchmark, not the
`ceggp.py` mutation/acceptance loop. The live `ceggp.py` path now invokes
`eqSat` per root and caches by canonical expression, reusing one sampled
parameter vector per output/class because parameters are not AST fields.
It does not overwrite the CGP genome: saturation builds a root-local
phenotype view for fitness, while original nodes and edges remain intact for
mutation. This preserves introns and allows later mutations to reactivate
material removed from the current phenotype.
The benchmark isolates rewrite/cache effects without claiming a full
evolutionary comparison. It uses a fixed parameter vector per
seed so the external-parameter limitation does not silently turn an
equivalence-cache hit into a different phenotype.

### Live-loop measurement and budget behavior

A controlled run of the real `ceggp.py` loop (`dent`, 100 nodes, 200 budget,
seeds 1–3, everything else identical) exposed a bug in how the budget was
counted. `count` was changed from "one unit per iteration that actually spent
evaluations" to "one unit per evaluated root". Because both modes then measure
the same thing — how many `fitness` calls were made — every evaluation skipped
by the equivalence cache was refunded as an extra iteration. The cache saved
nothing and only the mutation/reification overhead was paid twice:

| budget behavior | mode | iterations | fitness calls | wall | test IoU |
|---|---|---:|---:|---:|---:|
| per-root (current) | none | 132 avg | 2877 avg | 14.8 s | 0.0952 |
| per-root (current) | exact | 199 avg | **2854 avg (identical)** | 17.9 s (+21%) | 0.1003 |
| per-iteration (measured alternative) | none | 260 avg | 5640 avg | 25.1 s | 0.1047 |
| per-iteration (measured alternative) | exact | 261 avg | **3773 avg (−33%)** | 23.0 s | 0.1051 |

The current code uses per-root counting, as requested. The table shows its
tradeoff: skipped fitness evaluations are exchanged for additional search
iterations. The alternative per-iteration behavior saved evaluations and was
slightly faster in this small experiment. In both cases, `eqSat` itself cost
only 0.05–0.13 s per run (under 0.5% of wall time).

Other robustness fixes:

- `Equality saturation: ...` is now printed *before* the two score lines,
  because `parse.sh` reads the last line as the test score and the
  second-to-last as the training score.
- `compiled_expr` graphs passed through `clean_cache` after evaluation.
  `evaluate_egraph` stores one image-sized array per e-class unconditionally,
  and those graphs are long-lived, so without this each distinct canonical
  expression retained its arrays for the lifetime of the run.
- As requested, forced reevaluation continues to consult the equivalence
  cache, and canonical expressions are cached by graph identity and root.
- Dataset label columns are detected case-insensitively (`Label1` and `label`
  both work). Other small loop fixes handle restarts, outputs sharing a CGP
  column, empty intron sets, and outputs with no training fitness.

## Suggested next steps

1. Review the truncated search scope and decide whether a longer exhaustive
   run is worth the cost.
2. If parameter composition or binary-only rules are needed, approve a
   parameter/domain-aware rule representation before adding them.
3. Integrate saturation into the real CGP loop only after parameter vectors
   are included in phenotype/cache identity and rule application is bounded.
