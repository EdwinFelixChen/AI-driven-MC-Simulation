# Monte Carlo noise floor (MC rerun vs stored reference)

| Split | Case | Beam (cm) | Photons | MAE (%) | Gamma (%) |
|---|---|---|---|---|---|
| test | 15 | 2.1 | 10M | 0.50 | 100.0 |
| test | 15 | 2.1 | 32M | 0.34 | 100.0 |
| test | 1 | 5.6 | 10M | 1.50 | 88.2 |
| test | 1 | 5.6 | 32M | 1.03 | 97.1 |
| test | 39 | 7.8 | 10M | 2.11 | 74.6 |
| test | 39 | 7.8 | 32M | 1.46 | 88.9 |
| ood | 12 | 9.1 | 10M | 2.84 | 63.3 |
| ood | 12 | 9.1 | 32M | 1.95 | 79.2 |
| ood | 8 | 11.0 | 10M | 3.03 | 58.1 |
| ood | 8 | 11.0 | 32M | 2.11 | 75.4 |
| ood | 2 | 12.0 | 10M | 3.54 | 53.3 |
| ood | 2 | 12.0 | 32M | 2.45 | 69.7 |

## Noise or bug?

Error ratio (10M vs 32M photons): measured 1.45 ± 0.01, expected 1.45 if the disagreement is pure statistical noise.
A match means the MC-vs-MC disagreement is noise, not a physics error.
