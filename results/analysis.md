# Analysis of per-case results

## Settings and error thresholds

- **Flag threshold: uncertainty > 1.72** (the 80th percentile of in-distribution uncertainty; from settings.json). Cases above it are sent to Monte Carlo.
- **'Bad' case threshold: AI MAE > 7.02%** (the 80th percentile of in-distribution AI MAE). Used in section 3 to judge whether flagging caught the bad cases.
- **MAE** = mean |prediction - reference| as % of the max reference dose, measured only in voxels receiving > 10% of the max dose.
- **Gamma** = global 3% / 5 mm pass rate over the same > 10% region (on this 5 mm grid it is effectively a pure 3% dose test).
- **Clinical reference point: ~3%** dose agreement. Cases with AI MAE below 3%: 5/40 in-dist, 0/20 OOD.

## 1. AI error by beam width (in-distribution)

| Beam width | Cases | AI MAE (%) | AI gamma (%) | Uncertainty |
|---|---|---|---|---|
| 2-4 cm | 12 | 7.27 | 37.6 | 1.90 |
| 4-6 cm | 17 | 5.24 | 58.8 | 1.29 |
| 6-8 cm | 11 | 4.02 | 65.5 | 1.22 |

Correlation between beam width and AI error: -0.69 (negative = narrow beams are worse).

## 2. Flagged vs not flagged

| Set | Flagged? | Cases | AI MAE (%) | After hybrid (%) |
|---|---|---|---|---|
| In-dist | yes | 8 | 7.22 | 0.64 |
| In-dist | no | 32 | 5.09 | 5.09 |
| OOD | yes | 16 | 10.28 | 3.02 |
| OOD | no | 4 | 5.11 | 5.11 |

## 3. Did the uncertainty catch the bad cases?

'Bad' = AI MAE above 7.02% (in-distribution 80th percentile). 'Caught' = uncertainty above the flag threshold (1.72).

| Set | Cases | Bad cases | Caught (flagged) | Missed (not flagged) |
|---|---|---|---|---|
| In-dist | 40 | 8 | 5 | 3 |
| OOD | 20 | 14 | 14 | 0 |
| Total | 60 | 22 | 19 | 3 |

- Of the 12 worst AI cases, 12 were flagged.
- Flagged cases with below-median error (wasted MC runs): 1

Missed cases (bad, but uncertainty below the threshold):

| Split | Case | Beam width (cm) | AI MAE (%) | Uncertainty | Below threshold by |
|---|---|---|---|---|---|
| test | 9 | 3.0 | 8.86 | 1.69 | 0.03 |
| test | 18 | 5.9 | 8.44 | 1.40 | 0.32 |
| test | 8 | 3.6 | 7.46 | 1.47 | 0.25 |

## 4. Cost

- 24 of 60 cases sent to Monte Carlo, median 8.4 s each.

## 5. Compared with baseline (results/baseline/)

| Metric | Baseline | Now | Change |
|---|---|---|---|
| Flag threshold | 1.58 | 1.72 | +0.13 |
| In-dist AI MAE (%) | 5.52 | 5.51 | -0.01 |
| In-dist AI gamma (%) | 54.12 | 54.27 | +0.15 |
| OOD AI MAE (%) | 9.23 | 9.24 | +0.02 |
| OOD AI gamma (%) | 13.59 | 13.58 | -0.01 |
| In-dist hybrid MAE (%) | 4.14 | 4.20 | +0.06 |
| OOD hybrid MAE (%) | 3.61 | 3.44 | -0.17 |
| Cases sent to MC (%) | 38.33 | 40.00 | +1.67 |

