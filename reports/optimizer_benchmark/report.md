# Optimizer benchmark - Phase 3 report

- expressions: 10 (from sensitivity_mask.json), seeds K = 10, budget = 300 loss evaluations/run, master seed = 42
- tuners: cmaes (baseline), de (challenger), tpe (challenger); all tune only `mask_high` constants within their `range` bounds, starting from the same x0 per (expression, seed)
- objective: 1 - mean IoU (train split), integer constants (rounded/clipped); failed evaluations get PENALTY = 10.0 for every optimizer
- success rate = fraction of runs with final loss <= 1.05 x best-known loss of that expression

## Differentiability check (finite differences)

```
dent_Dent_01 (n=2): h=0.25: 7/8 zero grad; h=1.0: 4/8 zero grad; h=10.0: 2/8 zero grad
dent_Dent_03 (n=1): h=0.25: 2/4 zero grad; h=1.0: 0/4 zero grad; h=10.0: 0/4 zero grad
dent_Dent_06 (n=2): h=0.25: 8/8 zero grad; h=1.0: 8/8 zero grad; h=10.0: 2/8 zero grad
dent_Dent_10 (n=1): h=0.25: 2/4 zero grad; h=1.0: 0/4 zero grad; h=10.0: 0/4 zero grad
```

## Per-expression results

| expression | optimizer | median | IQR | best | median time (s) | success | median evals |
|---|---|---|---|---|---|---|---|
| dent_Dent_01 | cmaes | 0.7864 | 0.0000 | 0.7864 | 26.5 | 1.00 | 300 |
| dent_Dent_01 | de | 0.7864 | 0.0000 | 0.7864 | 26.4 | 1.00 | 300 |
| dent_Dent_01 | tpe | 0.7864 | 0.0000 | 0.7864 | 28.9 | 1.00 | 300 |
| dent_Dent_02 | cmaes | 0.4305 | 0.0000 | 0.4305 | 548.5 | 1.00 | 300 |
| dent_Dent_02 | de | 0.4305 | 0.0000 | 0.4305 | 549.6 | 1.00 | 300 |
| dent_Dent_02 | tpe | 0.4305 | 0.0000 | 0.4305 | 554.3 | 1.00 | 300 |
| dent_Dent_03 | cmaes | 0.5026 | 0.0000 | 0.5026 | 376.7 | 1.00 | 180 |
| dent_Dent_03 | de | 0.5026 | 0.0000 | 0.5026 | 610.4 | 0.90 | 300 |
| dent_Dent_03 | tpe | 0.5026 | 0.0000 | 0.5026 | 610.0 | 1.00 | 300 |
| dent_Dent_04 | cmaes | 0.9321 | 0.0429 | 0.9297 | 58.8 | 1.00 | 300 |
| dent_Dent_04 | de | 0.9312 | 0.0026 | 0.9297 | 60.2 | 1.00 | 300 |
| dent_Dent_04 | tpe | 0.9297 | 0.0000 | 0.9297 | 57.4 | 1.00 | 300 |
| dent_Dent_05 | cmaes | 0.9439 | 0.0001 | 0.9439 | 24.0 | 1.00 | 300 |
| dent_Dent_05 | de | 0.9439 | 0.0000 | 0.9439 | 24.0 | 1.00 | 300 |
| dent_Dent_05 | tpe | 0.9439 | 0.0000 | 0.9439 | 24.5 | 1.00 | 300 |
| dent_Dent_06 | cmaes | 0.3239 | 0.0000 | 0.2964 | 269.6 | 0.20 | 300 |
| dent_Dent_06 | de | 0.2964 | 0.0099 | 0.2964 | 102.9 | 0.80 | 300 |
| dent_Dent_06 | tpe | 0.2964 | 0.0000 | 0.2964 | 105.6 | 1.00 | 300 |
| dent_Dent_07 | cmaes | 0.8014 | 0.0518 | 0.7518 | 41.9 | 0.40 | 300 |
| dent_Dent_07 | de | 0.7518 | 0.0000 | 0.7518 | 42.5 | 0.90 | 300 |
| dent_Dent_07 | tpe | 0.7518 | 0.0000 | 0.7518 | 45.2 | 1.00 | 300 |
| dent_Dent_08 | cmaes | 0.7635 | 0.0000 | 0.7635 | 15.1 | 1.00 | 136 |
| dent_Dent_08 | de | 0.7635 | 0.0000 | 0.7635 | 33.8 | 1.00 | 300 |
| dent_Dent_08 | tpe | 0.7635 | 0.0000 | 0.7635 | 35.5 | 1.00 | 300 |
| dent_Dent_09 | cmaes | 0.7402 | 0.0269 | 0.7402 | 48.1 | 0.80 | 288 |
| dent_Dent_09 | de | 0.7402 | 0.0000 | 0.7402 | 51.1 | 1.00 | 300 |
| dent_Dent_09 | tpe | 0.7402 | 0.0000 | 0.7402 | 51.3 | 1.00 | 300 |
| dent_Dent_10 | cmaes | 0.6959 | 0.0000 | 0.6959 | 5.6 | 1.00 | 204 |
| dent_Dent_10 | de | 0.6985 | 0.0049 | 0.6959 | 7.9 | 1.00 | 300 |
| dent_Dent_10 | tpe | 0.6959 | 0.0000 | 0.6959 | 9.1 | 1.00 | 300 |

## Aggregate

- Friedman test on per-expression median losses: stat = 3.846, p = 0.1462

| optimizer | mean rank | win/tie/loss vs cmaes | Wilcoxon p (raw) | Wilcoxon p (Holm) |
|---|---|---|---|---|
| cmaes | 2.25 | - | - | - |
| de | 2.00 | 3/6/1 | 0.2733 | 0.2733 |
| tpe | 1.75 | 3/7/0 | 0.1088 | 0.2176 |

Wilcoxon signed-rank is computed on per-expression median final losses (n = 10 paired expressions); Holm-Bonferroni corrects the two challenger-vs-baseline comparisons.

## Ranking stability (order of the top-N expressions)

| pair | Spearman r | p | Kendall tau | p |
|---|---|---|---|---|
| cmaes vs de | 0.964 | 7.321e-06 | 0.911 | 2.976e-05 |
| cmaes vs tpe | 0.964 | 7.321e-06 | 0.911 | 2.976e-05 |
| de vs tpe | 1.000 | 6.647e-64 | 1.000 | 5.511e-07 |

## Convergence plots

- `convergence_per_expression.png` - median best-so-far with IQR band, per expression
- `convergence_aggregate.png` - median best-so-far with IQR band over all expressions and seeds

