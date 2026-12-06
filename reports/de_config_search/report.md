# Best DE configuration - search report

Protocol identical to the optimizer benchmark (same expressions, mask ranges, initial points, master seed 42, budget = 300 loss evaluations, loss = 1 - mean IoU train, integer constants, penalty 10.0); stage 1 screens on seeds [0, 1, 2], stage 2 completes seeds [3, 4, 5, 6, 7, 8, 9] for the top-2.

Scipy DE reference: strategy='best1bin', mutation=(0.5, 1.0) dither (scipy default), recombination=0.7, init = x0 + uniform rows (pop = max(5, 4*dim) rows), polish=False, tol=0, atol=-inf.

| config | runs | mean loss ratio | success | median evals-to-best | median time (s) |
|---|---|---|---|---|---|
| cur2best1bin | 100 | 1.0000 | 0.99 | 46 | 39 |
| pop15 | 100 | 1.0000 | 0.95 | 46 | 39 |
| pop30 | 30 | 1.0000 | 0.97 | 44 | 38 |
| F08 | 30 | 1.0002 | 0.97 | 22 | 41 |
| default | 100 | 1.0005 | 0.96 | 32 | 46 |
| CR09 | 30 | 1.0011 | 0.93 | 21 | 41 |
| rand1bin | 30 | 1.0085 | 0.93 | 48 | 41 |
| dither05-09 | 30 | 1.0095 | 0.90 | 27 | 41 |
| F05 | 30 | 1.0095 | 0.87 | 21 | 44 |
| CR03 | 30 | 1.0101 | 0.93 | 32 | 41 |
| rand2best1bin | 30 | 1.0171 | 0.87 | 38 | 45 |
| F03 | 30 | 1.0284 | 0.73 | 14 | 40 |

mean loss ratio = mean over expressions of (median final loss / best-known loss of that expression); success = fraction of runs within 1.05 x best-known. Configurations other than 'default' and the stage-2 finalists have 3 seeds; 'default' and finalists have 10.

## Per-expression median final loss

| expression | cur2best1bin | pop15 | pop30 | F08 | default | CR09 | rand1bin | dither05-09 | F05 | CR03 | rand2best1bin | F03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dent_Dent_01 | 0.7864 | 0.7864 | 0.7864 | 0.7866 | 0.7864 | 0.7864 | 0.7864 | 0.7865 | 0.7865 | 0.7864 | 0.7864 | 0.7866 |
| dent_Dent_02 | 0.4305 | 0.4305 | 0.4305 | 0.4310 | 0.4305 | 0.4305 | 0.4305 | 0.4310 | 0.4310 | 0.4305 | 0.4305 | 0.4305 |
| dent_Dent_03 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5026 | 0.5066 |
| dent_Dent_04 | 0.9297 | 0.9297 | 0.9297 | 0.9300 | 0.9312 | 0.9325 | 0.9297 | 0.9300 | 0.9297 | 0.9297 | 0.9297 | 0.9379 |
| dent_Dent_05 | 0.9439 | 0.9439 | 0.9439 | 0.9439 | 0.9439 | 0.9439 | 0.9439 | 0.9439 | 0.9475 | 0.9441 | 0.9441 | 0.9474 |
| dent_Dent_06 | 0.2964 | 0.2964 | 0.2964 | 0.2964 | 0.2964 | 0.2964 | 0.2964 | 0.3239 | 0.2964 | 0.3239 | 0.3239 | 0.3339 |
| dent_Dent_07 | 0.7518 | 0.7518 | 0.7518 | 0.7518 | 0.7518 | 0.7518 | 0.7518 | 0.7518 | 0.8198 | 0.7518 | 0.8014 | 0.8198 |
| dent_Dent_08 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 | 0.7635 |
| dent_Dent_09 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 | 0.7402 |
| dent_Dent_10 | 0.6959 | 0.6959 | 0.6959 | 0.6959 | 0.6985 | 0.7016 | 0.7548 | 0.6959 | 0.6959 | 0.7016 | 0.7045 | 0.7277 |
