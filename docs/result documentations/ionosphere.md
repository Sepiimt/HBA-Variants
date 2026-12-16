# Results: Ionosphere — D = 34

263 training and 88 test samples, 34 features (one is constant), positive class = good radar return. Small sample, many features: the regime where wrapper selection overfits the cross-validation most easily.

*Reference value (best fitness found by any run, **not** a proven optimum unless stated): 0.082988.*
All numbers below are generated from `results/benchmarks/knn/ionosphere/summary.json`; lower CV fitness is better, higher test accuracy is better.

## 1. Protocol B: every variant with its own settings (100 iterations, N = 30)

### Solution quality

| Variant | Runs | CV fitness, median [Q1–Q3] | CV fitness, mean ± SD | Best run | Test balanced accuracy, median [Q1–Q3] | Features, median | Mean pairwise Jaccard |
|---|---:|---|---|---:|---|---:|---:|
| HBA | 30 | 0.10339 [0.09388–0.10936] | 0.10230 ± 0.01017 | 0.08664 | 0.8661 [0.8365–0.8884] | 5 | 0.23 |
| α4CycρHBA | 30 | 0.12334 [0.11138–0.13589] | 0.12448 ± 0.01479 | 0.09579 | 0.8594 [0.8214–0.8956] | 5 | 0.16 |
| EHBA | 30 | 0.09179 [0.08781–0.10232] | 0.09431 ± 0.00841 | 0.08299 | 0.8627 [0.8415–0.8661] | 5 | 0.23 |
| IHBA | 30 | 0.09747 [0.09371–0.10787] | 0.10090 ± 0.01157 | 0.08299 | 0.8627 [0.8421–0.8711] | 5 | 0.21 |
| ODEHBA | 30 | 0.09356 [0.09086–0.09622] | 0.09308 ± 0.00524 | 0.08313 | 0.8516 [0.8142–0.8594] | 8 | 0.49 |
| DM-HBA | 30 | 0.12020 [0.10797–0.13570] | 0.12116 ± 0.01668 | 0.09399 | 0.8438 [0.8281–0.8438] | 11 | 0.33 |
| Random | 30 | 0.11230 [0.10636–0.11587] | 0.11033 ± 0.00845 | 0.09183 | 0.8571 [0.8415–0.8644] | 3 | 0.15 |
| SFS | 1 | 0.11295 [0.11295–0.11295] | 0.11295 ± 0.00000 | 0.11295 | 0.8906 [0.8906–0.8906] | 5 | — |

### Cost

| Variant | Iterations | Calls, median | Unique masks, median | Share unique | Time (s), median | Reached HBA-median quality (share of runs; median calls) |
|---|---:|---:|---:|---:|---:|---|
| HBA | 100 | 3030 | 533 | 18% | 16.4 | 50%; 349 |
| α4CycρHBA | 100 | 3030 | 250 | 8% | 7.3 | 3%; 605 |
| EHBA | 100 | 6060 | 1451 | 24% | 45.2 | 77%; 598 |
| IHBA | 100 | 5535 | 1589 | 27% | 49.7 | 63%; 746 |
| ODEHBA | 100 | 12562 | 2053 | 16% | 61.9 | 100%; 1149 |
| DM-HBA | 100 | 3030 | 502 | 18% | 15.9 | 17%; 1555 |
| Random | 100 | 3030 | 2812 | 93% | 81.0 | 20%; 1242 |
| SFS | — | 189 | 189 | 100% | 5.3 | never |

> "Reached HBA-median quality" = share of the 30 runs whose best-so-far fitness ever dropped to HBA's median final value (0.10339), and the median number of objective calls at which that happened. "Share unique" is the fraction of calls that were genuinely new feature subsets (the rest were cache hits).

**Reading the table.** EHBA (0.09179) and ODEHBA (0.09356) are clearly best, followed by IHBA (0.09747), HBA (0.10339), Random (0.11230), SFS (0.11295), DM-HBA (0.12020) and α4CycρHBA (0.12334). EHBA and ODEHBA are significantly better than HBA, α4CycρHBA, DM-HBA and Random; ODEHBA also beats IHBA. α4CycρHBA is significantly *worse than Random search*, and DM-HBA is not distinguishable from it. Against SFS's CV fitness ODEHBA wins in 100 % of runs, EHBA 97 %, IHBA 90 %, HBA 87 %, but Random only 50 %, DM-HBA 40 % and α4CycρHBA 30 %. Cost: ODEHBA 12 562 calls (4.1× HBA; 15.8 % unique), EHBA 6 060, IHBA 5 535. ODEHBA reaches HBA's median quality in 100 % of runs (median 1 149 calls); EHBA in 77 % (598 calls).

### Statistical comparison (CV fitness, Protocol B)

**CV fitness** (Kruskal–Wallis p = 8.36e-22)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | + | − | · | − | + | + |
| **α4CycρHBA** | − |  | − | − | − | · | − |
| **EHBA** | + | + |  | · | · | + | + |
| **IHBA** | · | + | · |  | − | + | + |
| **ODEHBA** | + | + | · | + |  | + | + |
| **DM-HBA** | − | · | − | − | − |  | · |
| **Random** | − | + | − | − | − | · |  |

`+` row variant significantly better than column variant, `−` significantly worse, `·` no significant difference (two-sided Mann–Whitney U, Holm-corrected, α = 0.05; 30 seeds per variant; SFS is deterministic and excluded).

## 2. Protocol A: equal budget of 3030 objective calls

Per-variant iteration counts are derived from Protocol B's measured cost (HBA 100, α4CycρHBA 100, EHBA 50, IHBA 54, ODEHBA 20, DM-HBA 100, Random 100, SFS None); variants with a fixed per-iteration cost (HBA, α4CycρHBA, DM-HBA, Random) run exactly as in Protocol B, so their rows are identical by construction.

| Variant | Runs | CV fitness, median [Q1–Q3] | CV fitness, mean ± SD | Best run | Test balanced accuracy, median [Q1–Q3] | Features, median | Mean pairwise Jaccard |
|---|---:|---|---|---:|---|---:|---:|
| HBA | 30 | 0.10339 [0.09388–0.10936] | 0.10230 ± 0.01017 | 0.08664 | 0.8661 [0.8365–0.8884] | 5 | 0.23 |
| α4CycρHBA | 30 | 0.12334 [0.11138–0.13589] | 0.12448 ± 0.01479 | 0.09579 | 0.8594 [0.8214–0.8956] | 5 | 0.16 |
| EHBA | 30 | 0.09357 [0.09099–0.10154] | 0.09647 ± 0.00983 | 0.08299 | 0.8661 [0.8504–0.8811] | 5 | 0.22 |
| IHBA | 30 | 0.10632 [0.09365–0.11132] | 0.10702 ± 0.01666 | 0.08313 | 0.8627 [0.8331–0.8996] | 4 | 0.23 |
| ODEHBA | 30 | 0.09473 [0.09018–0.10028] | 0.09620 ± 0.00851 | 0.08313 | 0.8594 [0.8281–0.8644] | 9 | 0.46 |
| DM-HBA | 30 | 0.12020 [0.10797–0.13570] | 0.12116 ± 0.01668 | 0.09399 | 0.8438 [0.8281–0.8438] | 11 | 0.33 |
| Random | 30 | 0.11230 [0.10636–0.11587] | 0.11033 ± 0.00845 | 0.09183 | 0.8571 [0.8415–0.8644] | 3 | 0.15 |
| SFS | 1 | 0.11295 [0.11295–0.11295] | 0.11295 ± 0.00000 | 0.11295 | 0.8906 [0.8906–0.8906] | 5 | — |

| Variant | Iterations | Calls, median | Unique masks, median | Share unique | Time (s), median | Reached HBA-median quality (share of runs; median calls)  Truncated runs | Budget used |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| HBA | 100 | 3030 | 533 | 18% | 16.3 | 50%; 349 | 0% | 100% |
| α4CycρHBA | 100 | 3030 | 250 | 8% | 7.4 | 3%; 605 | 0% | 100% |
| EHBA | 50 | 3030 | 1033 | 34% | 31.8 | 83%; 804 | 100% | 100% |
| IHBA | 54 | 2820 | 880 | 30% | 27.0 | 37%; 677 | 10% | 93% |
| ODEHBA | 20 | 3030 | 1938 | 64% | 57.9 | 80%; 1032 | 100% | 100% |
| DM-HBA | 100 | 3030 | 502 | 18% | 16.0 | 17%; 1555 | 0% | 100% |
| Random | 100 | 3030 | 2812 | 93% | 81.1 | 20%; 1242 | 0% | 100% |
| SFS | — | 189 | 189 | 100% | 5.8 | never | 0% | 6% |

**Equal budget.** EHBA (0.09357) and ODEHBA (0.09473) keep their lead at 3 030 calls (ODEHBA is cut by the cap in every run, completing about 20 of its iterations). IHBA falls to 0.10632 — *worse* than HBA (0.10339) — so its Protocol-B result was a budget effect. Ranking at equal cost: EHBA ≈ ODEHBA > HBA ≈ IHBA > Random ≈ SFS > DM-HBA > α4CycρHBA.

**CV fitness** (Kruskal–Wallis p = 2.74e-17)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | + | · | · | · | + | + |
| **α4CycρHBA** | − |  | − | − | − | · | − |
| **EHBA** | · | + |  | + | · | + | + |
| **IHBA** | · | + | − |  | − | + | · |
| **ODEHBA** | · | + | · | + |  | + | + |
| **DM-HBA** | − | · | − | − | − |  | · |
| **Random** | − | + | − | · | − | · |  |


## 3. Held-out test performance

Test data were never used during the search. Median over runs, Protocol B:

| Variant | Balanced acc. | Accuracy | F1 | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|
| HBA | 0.8661 | 0.8977 | 0.9244 | 0.9102 | 0.7810 |
| α4CycρHBA | 0.8594 | 0.8920 | 0.9206 | 0.9127 | 0.7707 |
| EHBA | 0.8627 | 0.8977 | 0.9237 | 0.9132 | 0.7793 |
| IHBA | 0.8627 | 0.8977 | 0.9231 | 0.9088 | 0.7777 |
| ODEHBA | 0.8516 | 0.8920 | 0.9206 | 0.9079 | 0.7707 |
| DM-HBA | 0.8438 | 0.8864 | 0.9180 | 0.9336 | 0.7638 |
| Random | 0.8571 | 0.8864 | 0.9153 | 0.9067 | 0.7531 |
| SFS | 0.8906 | 0.9205 | 0.9412 | 0.9506 | 0.8333 |

**Test balanced accuracy, Protocol B** (Kruskal–Wallis p = 0.0209)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | · | · | · | · | · | · |
| **α4CycρHBA** | · |  | · | · | · | · | · |
| **EHBA** | · | · |  | · | · | · | · |
| **IHBA** | · | · | · |  | · | · | · |
| **ODEHBA** | · | · | · | · |  | · | · |
| **DM-HBA** | · | · | · | · | · |  | · |
| **Random** | · | · | · | · | · | · |  |


**CV fitness and test accuracy disagree.** Kruskal–Wallis gives p = 0.021 (B) and 0.033 (A) for test balanced accuracy, but no pairwise difference survives Holm correction. SFS has the best test balanced accuracy (0.8906, 5 features) although its CV fitness is mid-table; every metaheuristic median is at most 0.866. With 88 test samples one error changes balanced accuracy by about 0.9–1.6 points (56 positive, 32 negative test samples), and SFS is a single deterministic run that cannot be tested, so this is suggestive, not conclusive. It is consistent with the metaheuristics over-fitting the 5-fold CV score (they optimise it hard, with 4–11 features chosen), a known risk for small samples.
### Which features were chosen

Feature indices are zero-based; index 1 is the constant column. Pooled over the six metaheuristics, feature 4 was chosen in 79 % of runs, feature 7 in 61 % and feature 0 in 59 %. ODEHBA is the most repeatable (mean pairwise Jaccard 0.49); the others sit at 0.15–0.33 and Random at 0.15. SFS selected features 0, 4, 5, 7 and 28.

## 4. Convergence

![Convergence on ionosphere](../figures/convergence-ionosphere.png)

*Median best-so-far CV fitness against objective calls (IQR bands). Curves of shorter runs end where their budget ends. Dashed lines are the baselines.*
