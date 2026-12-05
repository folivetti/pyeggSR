PHASE 1 - SCOPE

Objective
Measure how much the loss depends on each constant in the N expressions, using
global sensitivity analysis (SALib), so that later phases tune only what
matters, within sensible ranges.

Inputs (must be provided)
- The N expressions, with their constants and baseline values
- The dataset (X, y) and the loss function
- A fixed random seed

In scope (Phase 1)
- 1.1 Parameter sensitivity with SALib: Sobol variance-based analysis of every
  constant, classification (high / low), per-expression decision
  (skip / tune_high_only / full), and recommended search range for high constants
- Flagging of numerical problems (NaN, overflow, domain errors) in the samples
- Saving the results as a mask file for later phases

Out of scope (Phase 1)
- Changing expressions, constants, or baseline values
- Running any optimizer or changing tuning behaviour
- Choosing the final optimizer or search bounds (Phase 1 only recommends)
- Structural changes to the expressions

Method (Phase 1.1) - SALib, Sobol analysis
For each expression, separately:
1. Define the problem:
   - problem = {"num_vars": D, "names": [...], "bounds": [[lo, hi], ...]}
   - Bounds per constant: baseline ±50% (additive constants), or the same
     range in log-space (scale-like constants, using "dists": "logunif").
     If the baseline is ≈ 0, use an absolute interval. State the bounds used,
     since Sobol indices depend on them.
2. Sample: SALib.sample.sobol.sample(problem, N, calc_second_order=True, seed=SEED)
   - N is a power of 2 (e.g. 1024); cost = N * (2D + 2) loss evaluations.
   - If the cost is too high, use calc_second_order=False (cost = N * (D + 2)).
3. Evaluate: Y = loss(expression, constants=sample) for every row.
   - Replace NaN/inf with a large finite penalty (e.g. 10 × the 99th
     percentile of finite losses) and report the fraction of failed samples.
   - Use log10(loss) as the output if the loss spans orders of magnitude.
4. Analyze: SALib.analyze.sobol.analyze(problem, Y, calc_second_order=True)
   - S1: first-order index (the constant's own effect)
   - ST: total-order index (own effect + interactions)
   - S2: pairwise interactions (if computed)
   - S1_conf, ST_conf: 95% confidence intervals
5. Classify each constant:
   - "high": ST > 0.05 (or ST - ST_conf > 0.01)
   - "low": ST < 0.01
   - In between counts as "high" (conservative).
   - ST is the criterion because it includes interactions. A large gap
     ST - S1 means the constant acts mainly through interactions. State the
     thresholds used.
6. Check convergence: if the ST_conf of a constant is larger than its ST,
   double N and rerun, or mark it "uncertain".

Decision per expression
- "skip": all constants low and the baseline loss is acceptable.
- "tune_high_only": optimize only the high constants, fix the low ones at baseline.
- "full": most constants are high, or the sum of ST is much larger than the
  sum of S1 (strong interactions, so tune jointly).

Search range for high constants
- Keep the interval where the loss stays within 20% of L₀ when sweeping that
  constant alone, with the others at baseline. Report it within the sampled
  bounds.

Deliverables
1. One compact table per expression:
   constant | baseline | bounds used | S1 | ST | ST_conf | class | search range
2. One line per expression: skip / tune_high_only / full, with a one-sentence
   reason, and the list of strongly interacting pairs (from S2), if any
3. sensitivity_mask.json, readable by later phases:
   {
     "method": "SALib sobol",
     "N": 1024, "seed": 42,
     "thresholds": {"high": "ST > 0.05", "low": "ST < 0.01"},
     "expressions": {
       "<expr_id>": {
         "decision": "skip | tune_high_only | full",
         "constants": [...],
         "baseline": [...],
         "bounds": [[lo, hi], ...],
         "S1": [...], "ST": [...], "ST_conf": [...],
         "mask_high": [true, false, ...],
         "range": [[lo, hi], null, ...],
         "failed_fraction": 0.0
       }
     }
   }
   - mask_high[i] = true -> constant i is sensitive (tune it)
   - mask_high[i] = false -> constant i is robust (keep fixed)
   - range[i] = null for robust constants
   - The order of all arrays must match "constants".
4. A short closing note on whether the results should influence the optimizer
   choice or search bounds

Acceptance criteria
- Every constant of every expression has S1, ST, a class, and a table row
- The mask order matches the constants order, and the file loads without errors
- Thresholds, bounds, N, and seed are stated in the output
- Baseline values and expressions are unchanged
- Results are reproducible (same seed gives the same indices)

Assumptions and risks
- Sobol indices depend on the bounds chosen; a wider interval can make a
  robust constant look sensitive. The bounds are stated for that reason.
- Sobol indices are global over the sampled box, not local to the baseline
- Sobol is expensive when D is large (above about 10 constants). In that case,
  run SALib's Morris screening (SALib.sample.morris, SALib.analyze.morris)
  first, then Sobol only on the constants that pass the screening.
- Penalized NaN/inf samples can distort the indices; check failed_fraction
- Report train and validation losses separately if both exist

Phase boundary
Phase 1 ends when the tables and sensitivity_mask.json are delivered.
Later phases read the mask; they do not redo this analysis unless the
expressions or baselines change.