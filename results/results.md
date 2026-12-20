| Set | Cases | AI MAE (%) | AI gamma 3%/5mm (%) | Flagged | Hybrid MAE (%) | Hybrid gamma (%) | Spearman(uncertainty, MAE) |
|---|---|---|---|---|---|---|---|
| In-distribution test | 40 | 5.51 | 54.3 | 20% | 4.20 | 67.3 | 0.68 |
| Out-of-distribution | 20 | 9.24 | 13.6 | 80% | 3.44 | 54.7 | 0.94 |

Median AI inference: 3.3 ms per case, 259 ms with 100-pass uncertainty (mps). Median MC (1e+07 photons): 8.4 s per case (24 cases in 24 s wall time, run in parallel).

Flag threshold: uncertainty > 1.72 (the 80th percentile of in-distribution uncertainty; 100 MC-dropout passes, seed 0; fallback MC uses 1e+07 photons).

Error metrics: MAE = mean |prediction - reference| as % of max reference dose, over voxels receiving > 10% of max dose. Gamma = global 3%/5 mm pass rate over the same region. Clinical reference point: ~3% dose agreement.
