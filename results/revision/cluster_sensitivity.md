**Table. Cluster-robust sensitivity for the six coupled contrasts (28 tasks; seed-averaged per task; 95% percentile CIs).**

| Metric | Contrast | $\Delta$ | Task CI | Vehicle CI | Family CI | Two-way CI |
|---|---|---:|---|---|---|---|
| clean AUC | DANN - ERM | +0.0004 | [-0.0004, +0.0016] | [-0.0003, +0.0013] | [-0.0004, +0.0014] | [-0.0007, +0.0023] |
| clean AUC | ERM+AT - ERM | -0.0010 | [-0.0033, +0.0010] | [-0.0055, +0.0013] | [-0.0026, +0.0003] | [-0.0062, +0.0024] |
| clean AUC | DANN+AT - DANN | -0.0015 | [-0.0038, +0.0002] | [-0.0056, +0.0008] | [-0.0030, -0.0004] | [-0.0065, +0.0011] |
| clean AUC | DANN+AT - ERM | -0.0011 | [-0.0037, +0.0012] | [-0.0058, +0.0017] | [-0.0027, +0.0001] | [-0.0064, +0.0027] |
| clean AUC | DANN+AT - ERM+AT | -0.0001 | [-0.0010, +0.0009] | [-0.0004, +0.0006] | [-0.0010, +0.0011] | [-0.0014, +0.0014] |
| clean AUC | ERM+AT - DANN | -0.0015 | [-0.0037, +0.0004] | [-0.0053, +0.0009] | [-0.0033, +0.0003] | [-0.0062, +0.0018] |
| PGD AUC | DANN - ERM | +0.0090 | [+0.0013, +0.0180] | [-0.0006, +0.0241] | [+0.0032, +0.0158] | [-0.0045, +0.0269] |
| PGD AUC | ERM+AT - ERM | +0.0204 | [+0.0109, +0.0319] | [+0.0055, +0.0336] | [+0.0127, +0.0276] | [+0.0043, +0.0380] |
| PGD AUC | DANN+AT - DANN | +0.0121 | [+0.0030, +0.0218] | [+0.0027, +0.0274] | [+0.0027, +0.0213] | [-0.0024, +0.0320] |
| PGD AUC | DANN+AT - ERM | +0.0211 | [+0.0124, +0.0306] | [+0.0040, +0.0383] | [+0.0156, +0.0270] | [+0.0020, +0.0413] |
| PGD AUC | DANN+AT - ERM+AT | +0.0007 | [-0.0071, +0.0072] | [-0.0106, +0.0112] | [-0.0051, +0.0063] | [-0.0140, +0.0126] |
| PGD AUC | ERM+AT - DANN | +0.0114 | [+0.0003, +0.0224] | [-0.0050, +0.0278] | [+0.0007, +0.0196] | [-0.0107, +0.0322] |
| ECE | DANN - ERM | -0.0128 | [-0.0201, -0.0061] | [-0.0236, -0.0029] | [-0.0184, -0.0076] | [-0.0278, -0.0012] |
| ECE | ERM+AT - ERM | -0.0001 | [-0.0107, +0.0104] | [-0.0238, +0.0237] | [-0.0073, +0.0065] | [-0.0258, +0.0267] |
| ECE | DANN+AT - DANN | +0.0206 | [+0.0122, +0.0289] | [+0.0090, +0.0282] | [+0.0102, +0.0291] | [+0.0063, +0.0358] |
| ECE | DANN+AT - ERM | +0.0078 | [+0.0008, +0.0144] | [-0.0017, +0.0173] | [+0.0000, +0.0135] | [-0.0058, +0.0203] |
| ECE | DANN+AT - ERM+AT | +0.0079 | [+0.0012, +0.0148] | [-0.0063, +0.0221] | [+0.0039, +0.0121] | [-0.0072, +0.0237] |
| ECE | ERM+AT - DANN | +0.0127 | [+0.0024, +0.0227] | [-0.0082, +0.0336] | [+0.0039, +0.0192] | [-0.0108, +0.0360] |

**Variance decomposition of the task-level differences (additive two-way: vehicle + family + residual).**

| Metric | Contrast | Vehicle | Family | Residual |
|---|---|---:|---:|---:|
| clean AUC | DANN - ERM | 8% | 18% | 74% |
| clean AUC | ERM+AT - ERM | 44% | 12% | 45% |
| clean AUC | DANN+AT - DANN | 42% | 11% | 48% |
| clean AUC | DANN+AT - ERM | 37% | 9% | 54% |
| clean AUC | DANN+AT - ERM+AT | 4% | 32% | 64% |
| clean AUC | ERM+AT - DANN | 38% | 19% | 42% |
| PGD AUC | DANN - ERM | 36% | 15% | 49% |
| PGD AUC | ERM+AT - ERM | 23% | 13% | 64% |
| PGD AUC | DANN+AT - DANN | 29% | 25% | 46% |
| PGD AUC | DANN+AT - ERM | 51% | 10% | 39% |
| PGD AUC | DANN+AT - ERM+AT | 30% | 16% | 54% |
| PGD AUC | ERM+AT - DANN | 33% | 19% | 47% |
| ECE | DANN - ERM | 35% | 15% | 49% |
| ECE | ERM+AT - ERM | 76% | 11% | 13% |
| ECE | DANN+AT - DANN | 20% | 34% | 46% |
| ECE | DANN+AT - ERM | 31% | 26% | 42% |
| ECE | DANN+AT - ERM+AT | 64% | 9% | 27% |
| ECE | ERM+AT - DANN | 65% | 15% | 20% |

> Vehicle-cluster CIs are exact over all $4^4=256$ draws and are necessarily coarse with four clusters; family-cluster and two-way CIs use 20,000 Monte Carlo draws (seed 20261214). CR1 and CGM intervals are given in the CSV. The point estimates are unchanged; the question is only whether the direction and the minimum-effect claims survive.
